"""Collect and export an independent, exact-command attached-pack pilot."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from smolvla.data import FPS, GOAL_KEYS, JOINTS, LIVE_KEYS, PACK_REVISION, REPO_ID, SIZE
from smolvla.final_data import (
    COMPARISON_SEEDS, EQUIVALENT_PACK, MANIFEST, SELECTION_SEEDS, SEMANTICS,
    pinned_manifest, sha256, validate, validate_task_definitions, verify_files,
)
from smolvla import revised_pilot
from smolvla.safety import EXPORT_DELTA_LIMIT, box_margin, joint_origins

FIRST_SEED = 61000
LAST_SEED = 61999
MAX_EPISODE_STEPS = 1200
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


def make_expert(task, mock_suite, *, revised=False, feedback_prefix=0):
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    definitions = revised_pilot.tasks() if revised else tasks()
    validate_task_definitions(definitions, revised_pilot.benchmark_tasks(mock_suite) if revised else mock_suite)
    catalog = builtin_catalog()
    with TemporaryDirectory() as work:
        (Path(work) / "pilot.json").write_text(json.dumps(definitions[task]))
        load_packs(work, catalog)
    if revised:
        if feedback_prefix:
            raise ValueError("feedback collection is not enabled for the revised expert")
        return revised_pilot.make_expert(task, catalog, SIZE)
    from smolvla.expert import AttachedExpert

    expert = AttachedExpert(task, 0., record=False, debug=False, catalog=catalog, headless=True,
                            render_width=SIZE, square_frames=SIZE, max_steps=1200 if feedback_prefix else 900)
    expert.feedback_prefix = feedback_prefix
    return expert


def observed(raw):
    return np.r_[raw.joint_pos, raw.gripper]


def command(values):
    from rc_engine.schema import JointDelta

    return JointDelta(tuple(float(x) for x in values[:6]), float(values[6]))


def screen(expert, seed, *, revised=False):
    env = expert.env
    env.render = False
    if not env.enforce_safety_stop:
        raise ValueError("pilot requires RC_SAFETY_STOP=enforce")
    reset, step = env.reset, env.step
    raw_rows, actions, targets, measured_next, clean = [], [], [], [], []
    intents = []
    feedback_prefix = getattr(expert, "feedback_prefix", 0)
    grasp_misses, grasp_recovered, align_misses, align_recovered = set(), set(), set(), set()

    def record(action):
        values = np.array([*action.values, action.gripper], dtype=np.float32)
        # Keep the command exactly representable in the export without exceeding the limit.
        if feedback_prefix:
            np.testing.assert_array_equal([*action.values, action.gripper], values.astype(np.float64))
            intents.append(expert.adapter_intent.copy())
        else:
            values[:6] = np.clip(values[:6], -EXPORT_DELTA_LIMIT, EXPORT_DELTA_LIMIT)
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
    if revised:
        grasp, insert, recorder = expert._grasp_part, expert.insert_hole, expert.record_command
        go = expert.go
        scenario = env.task.task_id
        insert_name = insert_seat = None
        injected_grasp = injected_alignment = corrected_alignment = False
        awaiting_correction = False
        error_above = error_aligned = None
        suppress_grasp = False

        def audit_move(xy, z, rotation, grip, *args, **kwargs):
            nonlocal injected_alignment, awaiting_correction, corrected_alignment, error_above, error_aligned
            phase = kwargs.get("label")
            if suppress_grasp and phase in {"close", "lift"}:
                return go(xy, z, rotation, 1.0, *args, **kwargs)
            if scenario == "pilot_v2_alignment_recovery" and phase == "over hole" and not injected_alignment:
                injected_alignment = True
                go(np.asarray(xy) + [0.012, 0.0], z, rotation, grip, *args, **kwargs)
                error_above = float(np.linalg.norm(env.bolt_points(insert_name)["tip"][:2] - insert_seat))
                awaiting_correction = True
                return
            result = go(xy, z, rotation, grip, *args, **kwargs)
            if phase == "align bolt" and awaiting_correction:
                awaiting_correction = False
                error_aligned = float(np.linalg.norm(env.bolt_points(insert_name)["tip"][:2] - insert_seat))
                if error_above > 0.008 and error_aligned <= 0.005:
                    corrected_alignment = True
                    align_recovered.add(insert_name)
            return result

        def audit_grasp(name, *args, **kwargs):
            nonlocal suppress_grasp, injected_grasp
            before = env.part_pose(name)[0][2]
            suppress_grasp = scenario == "pilot_v2_grasp_recovery" and not injected_grasp
            injected_grasp |= suppress_grasp
            try:
                result = grasp(name, *args, **kwargs)
            finally:
                suppress_grasp = False
            if result and env.part_pose(name)[0][2] > before + 0.06:
                if name in grasp_misses:
                    grasp_recovered.add(name)
            else:
                grasp_misses.add(name)
            return result

        def audit_insertion(name, goal):
            nonlocal insert_name, insert_seat, awaiting_correction
            insert_name, insert_seat = name, np.asarray(env.seats[goal.seat].xy)
            try:
                placed = insert(name, goal)
            finally:
                awaiting_correction = False
            if not placed:
                align_misses.add(name)
            elif name in align_misses:
                align_recovered.add(name)
            return placed

        expert._grasp_part, expert.insert_hole, expert.go = audit_grasp, audit_insertion, audit_move
        expert.record_command = lambda _, dq, grip: clean.append(
            np.array([*dq, grip], dtype=np.float32))
    try:
        outcome = expert.run(seed)
    finally:
        env.reset, env.step = reset, step
        if revised:
            expert._grasp_part, expert.insert_hole, expert.go, expert.record_command = grasp, insert, go, recorder
    if env.protective_stop:
        outcome = f"stop:{env.protective_stop['limit']}"
    if outcome != "success":
        return outcome, {}
    trace = {"state": np.stack(raw_rows), "submitted": np.stack(actions),
             "target_after": np.stack(targets), "measured_after": np.stack(measured_next),
             "score": expert.score, "instruction": expert.instruction, "room": env.episode.room}
    if feedback_prefix:
        trace.update(adapter_intent=np.stack(intents), feedback_prefix=feedback_prefix)
    if revised:
        if ((scenario == "pilot_v2_grasp_recovery" and not grasp_recovered)
                or (scenario == "pilot_v2_alignment_recovery" and not corrected_alignment)):
            return "completed_without_verified_recovery", {"alignment_errors_m": (error_above, error_aligned)}
        trace["clean_intended_action"] = np.stack(clean)
        if trace["clean_intended_action"].shape != trace["submitted"].shape:
            raise ValueError(f"misaligned clean command trace for seed {seed}")
        trace["grasp_recovered"] = bool(grasp_recovered)
        trace["alignment_recovered"] = bool(align_recovered)
        if scenario == "pilot_v2_alignment_recovery":
            trace["alignment_errors_m"] = (error_above, error_aligned)
    return outcome, trace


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
    prefix = trace.get("feedback_prefix", 0)
    if prefix:
        from types import SimpleNamespace

        import torch

        from smolvla.policy import UR12eSmolVLA, format_chunk

        policy = UR12eSmolVLA()
        policy.policy = SimpleNamespace(reset=lambda: None)
        policy.memo = policy.episode = None
        policy.feedback_prefix = prefix
        policy.predict = lambda frame, *_: format_chunk(torch.from_numpy(frame), len(frame))
    for i, action in enumerate(trace["submitted"]):
        np.testing.assert_allclose(observed(raw), trace["state"][i], atol=1e-10, rtol=0)
        if prefix:
            if i % prefix == 0:
                chunk = policy.act_from_frame(trace["adapter_intent"][i:i + prefix], str(seed), i, raw.joint_pos)
            element = chunk["actions"][i % prefix]
            replayed = np.asarray([*element["values"], element["gripper"]])
            np.testing.assert_array_equal(replayed.view(np.uint64), action.astype(np.float64).view(np.uint64))
            action = replayed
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


def collect(task, first, last, limit, output, mock_suite, *, screen_only=False, revised=False):
    bounds = (revised_pilot.FIRST_SEED, revised_pilot.LAST_SEED) if revised else (FIRST_SEED, LAST_SEED)
    if not bounds[0] <= first <= last <= bounds[1] or limit < 1:
        raise ValueError("invalid pilot seed range or quota")
    expert = make_expert(task, mock_suite, revised=revised)
    output.mkdir(parents=True, exist_ok=False)
    outcomes = Counter()
    try:
        for seed in range(first, last + 1):
            outcome, trace = screen(expert, seed, revised=revised)
            outcomes[outcome] += 1
            recovery = (f"; grasp recovery={trace['grasp_recovered']}, alignment recovery={trace['alignment_recovered']}"
                        if revised and outcome == "success" else "")
            if "alignment_errors_m" in trace:
                recovery += f"; alignment errors [m]={trace['alignment_errors_m']}"
            print(f"{task} {seed}: {outcome} ({expert.steps} steps, {expert.score:.3f} points{recovery})", flush=True)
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


def export(episodes, output, uri, mock_suite, *, revised=False, feedback_prefix=0):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    definitions = revised_pilot.tasks() if revised else tasks()
    bounds = (revised_pilot.FIRST_SEED, revised_pilot.LAST_SEED) if revised else (FIRST_SEED, LAST_SEED)
    benchmarks = revised_pilot.benchmark_tasks(mock_suite) if revised else mock_suite
    validate_task_definitions(definitions, benchmarks)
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
    if revised:
        features["clean_intended_action"] = vector
    if feedback_prefix:
        features["adapter_intent"] = vector
    dataset = LeRobotDataset.create(
        REPO_ID, FPS, features, root=output, robot_type="ur12e_robotiq_2f140",
        video_backend="pyav", streaming_encoding=True, encoder_threads=1,
        encoder_queue_maxsize=MAX_EPISODE_STEPS,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=18, g=2),
    )
    records = []
    timings = Counter()
    try:
        for path in sorted(episodes):
            started = time.monotonic()
            with np.load(path) as archive:
                task, seed = archive["source_task"].item(), archive["seed"].item()
                if task not in definitions or not bounds[0] <= seed <= bounds[1]:
                    raise ValueError(f"ineligible source: {path}")
                action, state = archive["submitted"], archive["state"].astype(np.float32)
                if not 1 <= len(action) <= MAX_EPISODE_STEPS:
                    raise ValueError(f"invalid episode length: {path}")
                clean = archive["clean_intended_action"] if revised else None
                intent = archive["adapter_intent"] if feedback_prefix else None
                if feedback_prefix and (archive["feedback_prefix"].item() != feedback_prefix
                                        or intent.shape != action.shape or intent.dtype != np.float32):
                    raise ValueError(f"invalid feedback intent or prefix: {path}")
                repaired_grasp_rows = 0
                if task == "pilot_v2_grasp_recovery":
                    mismatch = clean[:, 6] != action[:, 6]
                    repaired_grasp_rows = int(mismatch.sum())
                    clean[mismatch, 6] = action[mismatch, 6]
                targets = [archive[key].astype(np.float32) for key in ("target_before", "target_after", "measured_after")]
                images, goal = archive["images"], archive["goals"]
                views = {key: np.ascontiguousarray(goal[:, :, i*3:i*3+3]) for i, key in enumerate(GOAL_KEYS)}
                prompt = archive["instruction"].item()
                timings["read_npz"] += time.monotonic() - started
                started = time.monotonic()
                for step in range(len(action)):
                    dataset.add_frame({
                        "task": prompt, "source_task": task, "seed": np.array([seed], dtype=np.int64),
                        "source_step": np.array([step], dtype=np.int64), "action": action[step],
                        "submitted_action": action[step], "observation.state": state[step],
                        **({"clean_intended_action": clean[step]} if revised else {}),
                        **({"adapter_intent": intent[step]} if feedback_prefix else {}),
                        **{key: values[step] for key, values in zip(("target_before", "target_after", "measured_after"), targets)},
                        **views, **{key: np.ascontiguousarray(images[step, :, :, i*3:i*3+3])
                                     for i, key in enumerate(LIVE_KEYS)},
                    })
                timings["add_frames"] += time.monotonic() - started
                started = time.monotonic()
                dataset.save_episode()
                timings["save_episode"] += time.monotonic() - started
                records.append({"task": task, "seed": seed, "frames": len(action),
                                "room": archive["room"].item(), "points": archive["score"].item()})
                if revised:
                    records[-1].update({key: archive[key].item() for key in ("grasp_recovered", "alignment_recovered")})
                    if repaired_grasp_rows:
                        records[-1]["legacy_grasp_gripper_repairs"] = repaired_grasp_rows
                    if "alignment_errors_m" in archive:
                        records[-1]["alignment_errors_m"] = archive["alignment_errors_m"].tolist()
    finally:
        started = time.monotonic()
        dataset.finalize()
        timings["finalize"] += time.monotonic() - started
    return finish_export(output, uri, definitions, benchmarks, records, timings, revised=revised,
                         feedback_prefix=feedback_prefix)


def finish_export(output, uri, definitions, benchmarks, records, timings, *, revised, feedback_prefix=0):
    started = time.monotonic()
    manifest = {
        "schema_version": 1, "dataset_uri": uri, "contestant_pack": PACK_REVISION,
        "equivalent_pack": EQUIVALENT_PACK, "joint_order": list(JOINTS), "action_semantics": SEMANTICS["delta"],
        "tasks": definitions, "generation": {"profile": "public", "reference_revision": "46885d9",
        "safety": "enforce", "noise": 0, "replay_verified": len(records), "records": records,
        "excluded_benchmark_seeds": [*COMPARISON_SEEDS, *SELECTION_SEEDS], "excluded_mock_suite": "zeroshot-mock-v1"},
        "files": {file.relative_to(output).as_posix(): sha256(file) for parent in ("data", "meta", "videos")
                  for file in sorted((output / parent).rglob("*")) if file.is_file()},
    }
    if revised:
        manifest["generation"].update(expert_revision=revised_pilot.EXPERT_REV,
                                      expert_sha256=revised_pilot.EXPERT_SHA256,
                                      noise=revised_pilot.DART_SIGMA_FRACTION,
                                      excluded_public_tasks=["bolt_to_tray", "bolt_and_nut_to_fixture"])
    if feedback_prefix:
        manifest["generation"]["feedback_prefix"] = feedback_prefix
    path = output / MANIFEST
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    timings["manifest"] = time.monotonic() - started
    started = time.monotonic()
    report = validate(output, uri, sha256(path), "delta", benchmarks)
    timings["preflight"] = time.monotonic() - started
    return {**report, "task_counts": dict(Counter(row["task"] for row in records)), "phase_seconds": dict(timings)}


def merge_exports(shards, output, uri, mocks):
    from lerobot.datasets.aggregate import aggregate_datasets

    roots, records = [], []
    definitions = revised_pilot.tasks()
    started = time.monotonic()
    for root, report in shards:
        manifest = pinned_manifest(root, report["dataset_uri"], report["manifest_sha256"], "delta")
        verify_files(root, manifest)
        generation = manifest["generation"]
        rows = generation["records"]
        if (generation.get("expert_revision") != revised_pilot.EXPERT_REV
                or generation.get("expert_sha256") != revised_pilot.EXPERT_SHA256
                or manifest["tasks"] != definitions
                or generation["replay_verified"] != report["episodes"] or len(rows) != report["episodes"]):
            raise ValueError(f"unverified revised export: {root}")
        records.extend(rows)
        roots.append(root)
    timings = {"verify_shards": time.monotonic() - started}
    if Counter(row["task"] for row in records) != revised_pilot.QUOTAS:
        raise ValueError("merged shards do not meet the revised pilot quotas")
    started = time.monotonic()
    aggregate_datasets([REPO_ID] * len(roots), REPO_ID, roots=roots, aggr_root=output,
                       concatenate_data=False, concatenate_videos=False)
    timings["aggregate"] = time.monotonic() - started
    return finish_export(output, uri, definitions, revised_pilot.benchmark_tasks(mocks), records, timings, revised=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*QUOTAS, *revised_pilot.QUOTAS])
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mock-suite", type=Path, required=True)
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--revised", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args.task, args.first, args.last, args.limit, args.output,
                             json.loads(args.mock_suite.read_text())["tasks"], screen_only=args.screen_only,
                             revised=args.revised)))


if __name__ == "__main__":
    main()
