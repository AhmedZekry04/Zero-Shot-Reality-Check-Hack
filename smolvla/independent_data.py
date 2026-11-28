"""Collect and export an independent, exact-command attached-pack pilot."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from smolvla.data import FPS, GOAL_KEYS, JOINTS, LIVE_KEYS, PACK_REVISION, REPO_ID, SIZE
from smolvla.final_data import EQUIVALENT_PACK, MANIFEST, SEMANTICS, sha256, validate, validate_task_definitions
from smolvla.safety import box_margin, joint_origins

FIRST_SEED = 61000
LAST_SEED = 61999
QUOTAS = {
    "pilot_m24_bolt_tray": 45,
    "pilot_m30_nut_tray": 35,
    "pilot_m16_bolt_bore": 20,
    "pilot_m36_nut_hex": 20,
}


def tasks():
    result = {}
    variants = (
        ("pilot_m24_bolt_tray", "bolt_m24x70", "tray", {"lying": 5, "standing": 1},
         ["Put the M24 bolt in the tray.", "Move the bolt into the tray."], [0.72, -0.16]),
        ("pilot_m30_nut_tray", "nut_m30", "tray", {"lying": 5, "on_edge": 1},
         ["Put the M30 nut in the tray.", "Move the nut into the tray."], [0.72, -0.15]),
        ("pilot_m16_bolt_bore", "bolt_m16x50", "bore_m16", {"lying": 5, "standing": 1},
         ["Insert the M16 bolt into its matching bore.", "Seat the bolt in its round hole."], [0.72, -0.16]),
        ("pilot_m36_nut_hex", "nut_m36", "hex_m36", {"lying": 5, "on_edge": 1},
         ["Put the M36 nut in its matching hex pocket.", "Seat the nut in the large hex pocket."], [0.72, -0.15]),
    )
    for name, part, seat, poses, instructions, xy in variants:
        result[name] = {"task_id": name, "kind": "tabletop", "visibility": "public",
                        "instructions": instructions,
                        "parts": [{"id": "piece", "part": part, "spawn": {
                            "xy": xy, "jitter": [0.035, 0.035], "yaw_deg": 0, "yaw_jitter_deg": 90,
                            "pose": poses}}],
                        "goals": [{"part": "piece", "seat": seat}]}
    return result


def make_expert(task, mock_suite):
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    from smolvla.expert import AttachedExpert

    definitions = tasks()
    validate_task_definitions(definitions, mock_suite)
    catalog = builtin_catalog()
    with TemporaryDirectory() as work:
        (Path(work) / "pilot.json").write_text(json.dumps(definitions[task]))
        load_packs(work, catalog)
    return AttachedExpert(task, 0., record=False, debug=False, catalog=catalog, headless=True,
                          render_width=SIZE, square_frames=SIZE, max_steps=900)


def observed(raw):
    return np.r_[raw.joint_pos, raw.gripper]


def command(values):
    from rc_engine.schema import JointDelta

    return JointDelta(tuple(float(x) for x in values[:6]), float(values[6]))


def screen(expert, seed):
    env = expert.env
    env.render = False
    if not env.enforce_safety_stop:
        raise ValueError("pilot requires RC_SAFETY_STOP=enforce")
    reset, step = env.reset, env.step
    raw_rows, actions, targets, measured_next = [], [], [], []

    def record(action):
        values = np.array([*action.values, action.gripper], dtype=np.float32)
        # Keep the command exactly representable in the export without exceeding the limit.
        limit = np.nextafter(np.float32(0.05), np.float32(0))
        values[:6] = np.clip(values[:6], -limit, limit)
        raw_rows.append(observed(expert.raw))
        actions.append(values)
        result = step(command(values))
        targets.append(env.target.copy())
        measured_next.append(result.obs.joint_pos.copy())
        return result

    def checked_start(*args, **kwargs):
        raw = reset(*args, **kwargs)
        if box_margin(joint_origins(raw.joint_pos)) < 0:
            raise ValueError(f"invalid reset pose for {seed}")
        return raw

    env.reset, env.step = checked_start, record
    try:
        outcome = expert.run(seed)
    finally:
        env.reset, env.step = reset, step
    if outcome != "success":
        return outcome, {}
    return outcome, {"state": np.stack(raw_rows), "submitted": np.stack(actions),
                     "target_after": np.stack(targets), "measured_after": np.stack(measured_next),
                     "score": expert.score, "instruction": expert.instruction, "room": env.episode.room}


def rendered_replay(expert, seed, trace):
    env = expert.env
    env.render = True
    try:
        raw = env.reset(seed, {"profile": "public"})
        goal = expert.frames(env.spec.episode_goal.frames())
    finally:
        env.render = False
    if box_margin(joint_origins(raw.joint_pos)) < 0:
        raise ValueError(f"invalid reset pose for {seed}")
    env.model.vis.quality.shadowsize = 512
    frames, target_before = [], []
    for i, action in enumerate(trace["submitted"]):
        np.testing.assert_allclose(observed(raw), trace["state"][i], atol=1e-10, rtol=0)
        frames.append(expert.frames({cam.name: env._grab(env.data, cam.name,
                                      (SIZE, round(SIZE * cam.height / cam.width))) for cam in env.spec.cameras}))
        target_before.append(env.target.copy())
        result = env.step(command(action))
        raw = result.obs
        np.testing.assert_allclose(env.target, trace["target_after"][i], atol=1e-10, rtol=0)
        np.testing.assert_allclose(raw.joint_pos, trace["measured_after"][i], atol=1e-10, rtol=0)
        if env.protective_stop or (i + 1 < len(trace["submitted"]) and result.done):
            raise ValueError(f"replay ended early at {seed}/{i}")
    if not result.success or abs(result.score - trace["score"]) > 1e-7:
        raise ValueError(f"replay did not reproduce the official result for seed {seed}")
    return {**trace, "target_before": np.stack(target_before), "images": np.stack(frames), "goals": goal,
            "source_task": expert.env.task.task_id, "seed": seed}


def collect(task, first, last, limit, output, mock_suite, *, screen_only=False):
    if not FIRST_SEED <= first <= last <= LAST_SEED or limit < 1:
        raise ValueError("invalid pilot seed range or quota")
    expert = make_expert(task, mock_suite)
    output.mkdir(parents=True, exist_ok=False)
    outcomes = Counter()
    try:
        for seed in range(first, last + 1):
            outcome, trace = screen(expert, seed)
            outcomes[outcome] += 1
            print(f"{task} {seed}: {outcome} ({expert.steps} steps, {expert.score:.3f} points)", flush=True)
            if outcome == "success" and not screen_only:
                episode = rendered_replay(expert, seed, trace)
                if outcomes["success"] == 1 and os.environ.get("MUJOCO_GL") == "egl":
                    from OpenGL.GL import GL_RENDERER, glGetString

                    renderer = (glGetString(GL_RENDERER) or b"unknown").decode()
                    print(f"{task} OpenGL renderer: {renderer}", flush=True)
                    if "NVIDIA" not in renderer:
                        raise RuntimeError(f"expected NVIDIA EGL rendering, got {renderer}")
                np.savez_compressed(output / f"{seed}.npz", **episode)
            if outcomes["success"] >= limit:
                break
    finally:
        expert.env.close()
    (output / "receipt.json").write_text(json.dumps(dict(outcomes)) + "\n")
    return dict(outcomes)


def export(episodes, output, uri, mock_suite):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    definitions = tasks()
    validate_task_definitions(definitions, mock_suite)
    vector = {"dtype": "float32", "shape": (7,), "names": None}
    joints = {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
    camera = {"dtype": "video", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channels"]}
    features = {
        **dict.fromkeys(("action", "observation.state", "submitted_action"), vector),
        **dict.fromkeys(("target_before", "target_after", "measured_after"), joints),
        "source_task": {"dtype": "string", "shape": (1,), "names": None},
        **dict.fromkeys(("seed", "source_step"), {"dtype": "int64", "shape": (1,), "names": None}),
        **dict.fromkeys(LIVE_KEYS + GOAL_KEYS, camera),
    }
    dataset = LeRobotDataset.create(
        REPO_ID, FPS, features, root=output, robot_type="ur12e_robotiq_2f140",
        video_backend="pyav", streaming_encoding=True, encoder_threads=1,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=18, g=2),
    )
    stats = Counter()
    records = []
    try:
        for path in sorted(episodes):
            with np.load(path) as archive:
                task, seed = archive["source_task"].item(), archive["seed"].item()
                if task not in definitions or not FIRST_SEED <= seed <= LAST_SEED:
                    raise ValueError(f"ineligible source: {path}")
                action, state = archive["submitted"], archive["state"].astype(np.float32)
                targets = [archive[key].astype(np.float32) for key in ("target_before", "target_after", "measured_after")]
                images, goal = archive["images"], archive["goals"]
                views = {key: np.ascontiguousarray(goal[:, :, i*3:i*3+3]) for i, key in enumerate(GOAL_KEYS)}
                prompt = archive["instruction"].item()
                for step in range(len(action)):
                    dataset.add_frame({
                        "task": prompt, "source_task": task, "seed": np.array([seed], dtype=np.int64),
                        "source_step": np.array([step], dtype=np.int64), "action": action[step],
                        "submitted_action": action[step], "observation.state": state[step],
                        **{key: values[step] for key, values in zip(("target_before", "target_after", "measured_after"), targets)},
                        **views, **{key: np.ascontiguousarray(images[step, :, :, i*3:i*3+3])
                                     for i, key in enumerate(LIVE_KEYS)},
                    })
                dataset.save_episode()
                stats[task] += 1
                records.append({"task": task, "seed": seed, "frames": len(action),
                                "room": archive["room"].item(), "points": archive["score"].item()})
    finally:
        dataset.finalize()
    manifest = {
        "schema_version": 1, "dataset_uri": uri, "contestant_pack": PACK_REVISION,
        "equivalent_pack": EQUIVALENT_PACK, "joint_order": list(JOINTS), "action_semantics": SEMANTICS["delta"],
        "tasks": definitions, "generation": {"profile": "public", "reference_revision": "46885d9",
        "safety": "enforce", "noise": 0, "replay_verified": len(records), "records": records,
        "excluded_benchmark_seeds": list(range(9000, 9004)), "excluded_mock_suite": "zeroshot-mock-v1"},
        "files": {file.relative_to(output).as_posix(): sha256(file) for parent in ("data", "meta", "videos")
                  for file in sorted((output / parent).rglob("*")) if file.is_file()},
    }
    path = output / MANIFEST
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {**validate(output, uri, sha256(path), "delta", mock_suite), "task_counts": dict(stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=QUOTAS)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mock-suite", type=Path, required=True)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args.task, args.first, args.last, args.limit, args.output,
                             json.loads(args.mock_suite.read_text())["tasks"], screen_only=args.screen_only)))


if __name__ == "__main__":
    main()
