"""Generate successful seed-indexed LeRobot v3 demonstrations."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "training" / "tasks.json"
PROFILE = ROOT / "training" / "wide.json"
DISTRACTORS = ROOT / "training" / "distractors" / "manifest.json"
CAMERAS = ("left", "right", "wrist")
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
    "observation.velocity": {"dtype": "float32", "shape": (6,), "names": JOINTS},
    "action": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    **{f"observation.images.{cam}": {"dtype": "video", "shape": (360, 640, 3),
                                     "names": ["height", "width", "channels"]} for cam in CAMERAS},
}


def pick_variants(value):
    names = [t["task_id"] for t in json.loads(TASKS.read_text())["tasks"]]
    chosen = names if value == "all" else value.split(",")
    if len(chosen) != len(set(chosen)) or set(chosen) - set(names):
        raise ValueError(f"expected unique task IDs from {', '.join(names)}")
    return chosen


def shard_arguments(run, variants, seed_start, seed_stop, episodes_per_variant, seeds_per_worker,
                    successful_per_variant, noise, extra_distractors):
    if not (0 <= seed_start < seed_stop and seeds_per_worker > 0
            and episodes_per_variant >= 0 and successful_per_variant >= 0):
        raise ValueError("invalid seed range, shards, or episode limit")
    if successful_per_variant:
        return [(run, variant, seed_start, seed_stop, successful_per_variant, noise, extra_distractors)
                for variant in variants]
    stop = min(seed_stop, seed_start + episodes_per_variant) if episodes_per_variant else seed_stop
    return [(run, variant, start, min(start + seeds_per_worker, stop), 0, noise, extra_distractors)
            for variant in variants for start in range(seed_start, stop, seeds_per_worker)]


def packed_shards(run, variants, seed_start, seed_stop, quota, per_process, noise, extra_distractors):
    if not 0 < per_process <= quota:
        raise ValueError("successes per process must be between one and the per-variant quota")
    stripes = (quota + per_process - 1) // per_process
    width = (seed_stop - seed_start) // stripes
    if width < per_process:
        raise ValueError("insufficient disjoint seeds for packed success quotas")
    return [(run, variant, seed_start + stripe * width,
             seed_stop if stripe == stripes - 1 else seed_start + (stripe + 1) * width,
             min(per_process, quota - stripe * per_process), noise, extra_distractors)
            for stripe in range(stripes) for variant in variants]


def generate_shard(arg):
    root, variant, start, stop, success_limit, noise, extra_distractors, backend = arg
    os.environ["MUJOCO_GL"] = backend
    return generate(variant, start, stop, 0, Path(root) / "shards" / f"{variant}-{start}-{stop}",
                    noise, render_backend=backend, distractors=DISTRACTORS if extra_distractors else None,
                    success_limit=success_limit)


def dataset_at(path, dataset_class):
    from lerobot.configs.video import RGBEncoderConfig

    return dataset_class.create(
        repo_id=f"training/{path.parent.name}", root=path, fps=20, features=FEATURES,
        robot_type="ur12e_robotiq_2f140", video_backend="pyav", streaming_encoding=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, preset="veryfast", g=2),
        encoder_threads=1,
    )


def gl_renderer(require_nvidia=False):
    import mujoco
    from OpenGL import GL

    ctx = mujoco.GLContext(32, 32)
    try:
        ctx.make_current()
        value = GL.glGetString(GL.GL_RENDERER)
        if value is None:
            raise RuntimeError("OpenGL context did not report a renderer")
        renderer = value.decode()
    finally:
        ctx.free()
    if require_nvidia and "NVIDIA" not in renderer.upper():
        raise RuntimeError(f"expected NVIDIA EGL, got {renderer}")
    return renderer


def generate(variant, start, stop, limit, out, noise=0.05, profile=PROFILE, *,
             render_backend=None, distractors=None, success_limit=0):
    """Try seeds in [start, stop), with optional attempt and success limits."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image
    from policy.skills import Expert
    from tools.training_sim import RejectedLayout, TrainingEnv, engine_revision, load_profile, load_tasks

    if not (0 <= start < stop and limit >= 0 and success_limit >= 0 and 0 <= noise <= 1):
        raise ValueError("invalid seed range, episode limit, or DART noise fraction")
    tick = time.perf_counter()
    revision = engine_revision()
    renderer = gl_renderer(require_nvidia=render_backend == "egl") if render_backend else None
    if renderer:
        print(f"{variant}: {render_backend} renderer: {renderer}", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tasks = load_tasks(TASKS, distractors)
    env = TrainingEnv(tasks[variant], load_profile(profile))
    expert = Expert(variant, noise, env=env, max_steps=1200, noise_all_moves=True, goal_attempts=1, safe_path_ik=True)
    ds = None
    episodes = []
    try:
        for seed in range(start, min(stop, start + limit) if limit else stop):
            env.render = False
            expert.record = None
            try:
                status = expert.run(seed)
            except RejectedLayout as exc:
                episodes.append({"seed": seed, "success": False, "status": "rejected_layout", "reason": str(exc)})
                print(f"{variant} seed={seed} rejected_layout: {exc}", flush=True)
                continue
            item = {"seed": seed, "success": status == "success", "status": status, "steps": expert.steps,
                    "score": expert.score, "room": env.episode.room, "instruction": expert.instruction,
                    "dart_joint_limit_rad": 0.05, "dart_sigma_fraction": noise,
                    "dart_seed_sequence": [seed, 7919], "dart_noisy_move_steps_only": True}
            if status == "protective_stop":
                item["protective_stop"] = env.protective_stop
            if item["success"]:
                if ds is None:
                    ds = dataset_at(out / "dataset", LeRobotDataset)
                noise_squares = []
                n = 0

                def record(obs, action, done, clean, executed):
                    nonlocal n
                    n += 1
                    noise_squares.append(float(np.mean((executed - clean) ** 2)))
                    ds.add_frame({
                        "task": expert.instruction,
                        "observation.state": np.r_[obs.joint_pos, obs.gripper].astype(np.float32),
                        "observation.velocity": obs.joint_vel.astype(np.float32),
                        "action": action, "next.done": np.array([done], dtype=bool),
                        **{f"observation.images.{cam}": obs.images[cam] for cam in CAMERAS},
                    })

                item["episode_index"] = ds.num_episodes
                keep_sample = ds.num_episodes == 0
                sample = {}

                def record_with_sample(obs, *args):
                    if keep_sample and not sample:
                        sample.update({cam: obs.images[cam].copy() for cam in CAMERAS})
                    record(obs, *args)

                expert.record = record_with_sample
                env.render = True
                replay = expert.run(seed)
                if replay == "protective_stop":
                    ds.clear_episode_buffer(delete_images=True)
                    item.update(success=False, status=replay, protective_stop=env.protective_stop)
                    del item["episode_index"]
                elif replay != "success" or n != item["steps"]:
                    raise RuntimeError(f"rendered replay diverged from seed {seed} physics screening")
                else:
                    ds.save_episode()
                    item["dart_rms_rad"] = float(np.sqrt(np.mean(noise_squares)))
                    item["goal_capture"] = env.episode_goal.capture
                    if keep_sample:
                        for cam in CAMERAS:
                            Image.fromarray(sample[cam]).save(out / f"sample-{cam}.png")
                        for cam, image in env.episode_goal.frames().items():
                            Image.fromarray(image).save(out / f"sample-goal-{cam}.png")
            episodes.append(item)
            print(f"{variant} seed={seed} {item['status']} steps={item['steps']} score={item['score']:.2f}", flush=True)
            if success_limit and ds is not None and ds.num_episodes >= success_limit:
                break
    finally:
        env.close()
        if ds is not None:
            ds.finalize()
    report = {"variant": variant, "seed_start": start, "seed_stop": stop,
              "attempted": len(episodes), "successful": sum(ep["success"] for ep in episodes),
              "engine_revision": revision,
              "protective_stops": sum(ep["status"] == "protective_stop" for ep in episodes),
              "worker_seconds": time.perf_counter() - tick, "episodes": episodes,
              "render_backend": render_backend, "renderer": renderer,
              "extra_distractors": distractors is not None}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{variant}: {report['successful']}/{report['attempted']} successes; "
          f"{report['protective_stops']} protective stops", flush=True)
    return report


def merge_shards(shards, out):
    from lerobot.datasets.aggregate import aggregate_datasets

    out = Path(out)
    shards = [Path(p) for p in shards]
    if out.exists():
        raise FileExistsError(out)
    included = []
    provenance = []
    seen = set()
    revisions = set()
    for shard in sorted(shards):
        report = json.loads((shard / "report.json").read_text())
        revisions.add(report.get("engine_revision"))
        for ep in report["episodes"]:
            key = report["variant"], ep["seed"]
            if key in seen:
                raise ValueError(f"overlapping variant and seed across shards: {key}")
            seen.add(key)
            if ep["success"]:
                provenance.append({**ep, "episode_index": len(provenance), "variant": key[0]})
        if report["successful"]:
            included.append(shard / "dataset")
    if not included:
        raise ValueError("no successful episodes in selected shards")
    if len(revisions) != 1 or None in revisions:
        raise ValueError("merge requires shards from the same safety-enabled engine revision")
    aggregate_datasets([f"training/{p.parent.name}" for p in included], "training/merged",
                       roots=included, aggr_root=out)
    (out / "dart_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (out / "engine_revision.txt").write_text(revisions.pop() + "\n")


def verify_merged(out):
    from collections import Counter

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("training/merged", root=out, video_backend="pyav")
    provenance = json.loads((out / "dart_provenance.json").read_text())
    if ds.fps != 20 or ds.num_episodes != len(provenance):
        raise ValueError("merged dataset and provenance do not match")
    if [row["episode_index"] for row in provenance] != list(range(ds.num_episodes)):
        raise ValueError("merged provenance has non-contiguous episode indices")
    offset = 0
    checked = set()
    for row in provenance:
        if row["variant"] not in checked:
            item = ds[offset + row["steps"] - 1]
            if int(item["episode_index"]) != row["episode_index"] or not bool(item["next.done"]):
                raise ValueError(f"failed terminal-frame readback for {row['variant']}")
            if any(tuple(item[f"observation.images.{cam}"].shape) != (3, 360, 640) for cam in CAMERAS):
                raise ValueError(f"failed camera readback for {row['variant']}")
            checked.add(row["variant"])
        offset += row["steps"]
    if len(ds) != offset:
        raise ValueError("merged dataset frame count differs from provenance")
    return {"episodes": ds.num_episodes, "frames": len(ds),
            "episodes_per_variant": dict(Counter(row["variant"] for row in provenance)),
            "dataset_bytes": sum(path.stat().st_size for path in out.rglob("*") if path.is_file())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", required=True, type=Path)
    parser.add_argument("--variants", default="all")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-stop", type=int, required=True)
    parser.add_argument("--episodes-per-variant", type=int, default=0, help="attempt cap, zero uses the whole range")
    parser.add_argument("--successful-per-variant", type=int, default=0, help="stop after this many successful demos")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--distractors", type=Path, help="optional extra distractor manifest")
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine_dir.resolve()))
    for variant in pick_variants(args.variants):
        generate(variant, args.seed_start, args.seed_stop, args.episodes_per_variant,
                 args.out / f"{variant}-{args.seed_start}-{args.seed_stop}", args.noise, args.profile,
                 distractors=args.distractors, success_limit=args.successful_per_variant)


if __name__ == "__main__":
    main()
