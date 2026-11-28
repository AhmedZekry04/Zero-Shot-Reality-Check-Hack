"""Convert pinned expert shards to an offline UR12e LeRobot v3 dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FPS = 20
REPO_ID = "zeroshot/smolvla-ur12e-train"
CAMERAS = ("wrist", "left", "right")
LIVE_KEYS = tuple(f"observation.images.camera{i}" for i in range(1, 4))
GOAL_KEYS = tuple(f"observation.images.goal_camera{i}" for i in range(1, 4))
SIZE = 224
PACK_REVISION = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def demo_shards(source: Path) -> list[Path]:
    return sorted(source.glob("*_part*.npz"))


def conversion_name(shards: list[str], limit: int) -> str:
    if limit < 0:
        raise ValueError("episode limit must not be negative")
    key = json.dumps([PACK_REVISION, sorted(shards)])
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return f"lerobot-{limit}-{digest}" if limit else f"lerobot-{digest}"


def shard_episodes(path: Path):
    with np.load(path) as shard:
        state, action, seeds, prompts = (shard[key] for key in ("props", "acts", "eps", "instr"))
        live, goals, goal_seeds = (shard[key] for key in ("imgs", "goals", "goal_eps"))
    count = len(seeds)
    if (count == 0 or state.shape != (count, 7) or action.shape != (count, 7)
            or prompts.shape != (count,) or live.shape != (count, SIZE, SIZE, 9)
            or goals.shape != (len(goal_seeds), SIZE, SIZE, 9)
            or live.dtype != np.uint8 or goals.dtype != np.uint8
            or not np.isfinite(state).all() or not np.isfinite(action).all()
            or np.any(np.abs(action[:, :6]) > 0.050001)
            or np.any((action[:, 6] < 0) | (action[:, 6] > 1))):
        raise ValueError(f"invalid episode arrays in {path}")
    boundaries = np.r_[0, np.flatnonzero(seeds[1:] != seeds[:-1]) + 1, count]
    episode_seeds = seeds[boundaries[:-1]].tolist()
    if (len(set(episode_seeds)) != len(episode_seeds)
            or len(set(goal_seeds.tolist())) != len(goal_seeds)
            or set(episode_seeds) != set(goal_seeds.tolist())):
        raise ValueError(f"mismatched episode and goal identifiers in {path}")
    goal_by_seed = dict(zip(goal_seeds, goals))
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        seed, prompt = int(seeds[start]), str(prompts[start])
        if not prompt.strip() or not np.all(prompts[start:end] == prompt):
            raise ValueError(f"instruction changes or is empty in {path}, seed {seed}")
        yield seed, prompt, state[start:end], action[start:end], live[start:end], goal_by_seed[seed]


def convert(source: Path, output: Path, limit: int = 0) -> dict:
    from infra.training_pack import FIRST_SEED, LAST_SEED, pack
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    if limit < 0:
        raise ValueError("episode limit must not be negative")
    valid_tasks = {spec["task_id"] for spec in pack()["tasks"]}
    paths = demo_shards(source)
    if not paths:
        raise ValueError(f"no demonstration shards in {source}")
    tasks: dict[str, list[tuple[Path, dict]]] = {}
    for path in paths:
        stem = path.stem.rsplit("_part", 1)[0]
        receipt = json.loads(path.with_name(stem + ".json").read_text())
        task = receipt["task"]
        if (task not in valid_tasks or receipt.get("noise") != 0
                or receipt.get("reference_revision") != "46885d9"
                or receipt.get("contestant_pack") != PACK_REVISION
                or not FIRST_SEED <= receipt["first"] <= receipt["last"] <= LAST_SEED
                or stem != f"{task}_{receipt['first']}-{receipt['last']}"):
            raise ValueError(f"{path} does not have an exact-command training-only receipt")
        tasks.setdefault(task, []).append((path, receipt))
    feature = {"dtype": "video", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channels"]}
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": [*JOINTS, "gripper_opening"]},
        "action": {"dtype": "float32", "shape": (7,), "names": [*JOINTS, "gripper_target"]},
        **{key: feature.copy() for key in (*LIVE_KEYS, *GOAL_KEYS)},
    }
    dataset = LeRobotDataset.create(
        REPO_ID, FPS, features, root=output, robot_type="ur12e_robotiq_2f140",
        video_backend="pyav", streaming_encoding=True, encoder_threads=1,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=18, g=2),
    )
    provenance = []
    seen = set()
    streams = {task: iter(items) for task, items in tasks.items()}
    episode_streams = {task: iter(()) for task in tasks}

    def with_range(path, first, last):
        for episode in shard_episodes(path):
            yield episode, first, last

    try:
        while streams and (not limit or len(provenance) < limit):
            for task in list(streams):
                item = next(episode_streams[task], None)
                while item is None:
                    entry = next(streams[task], None)
                    if entry is None:
                        del streams[task]
                        break
                    path, receipt = entry
                    episode_streams[task] = with_range(path, receipt["first"], receipt["last"])
                    item = next(episode_streams[task], None)
                if item is None:
                    continue
                (seed, prompt, states, actions, frames, goal), first, last = item
                if not first <= seed <= last or (task, seed) in seen:
                    raise ValueError(f"out-of-range or duplicate demonstration: {task}/{seed}")
                seen.add((task, seed))
                goal_frame = {key: np.ascontiguousarray(goal[:, :, 3*i:3*i+3])
                              for i, key in enumerate(GOAL_KEYS)}
                for state, action, frame in zip(states, actions, frames):
                    dataset.add_frame({
                        "task": prompt, "observation.state": state, "action": action, **goal_frame,
                        **{key: np.ascontiguousarray(frame[:, :, 3*i:3*i+3])
                           for i, key in enumerate(LIVE_KEYS)},
                    })
                dataset.save_episode()
                provenance.append({"task": task, "seed": seed, "frames": len(states)})
                if limit and len(provenance) >= limit:
                    break
    finally:
        dataset.finalize()
    if not provenance:
        raise ValueError("no eligible episodes to convert")
    result = {"episodes": len(provenance), "frames": sum(row["frames"] for row in provenance),
              "fps": FPS, "source": str(source), "contestant_pack": PACK_REVISION,
              "source_shards": [path.name for path in paths], "records": provenance}
    (output / "conversion.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    result = convert(args.source, args.output, args.limit)
    print(f"Converted {result['episodes']} episodes and {result['frames']} frames", flush=True)
