"""Measure phase coverage and first-action BC validation error on audit traces (no training)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from policy.bc import BCPolicy
from tools.audit.phase_eval import PHASES
from tools.audit.visual_ablation import action_rows


def offline(traces, weights, stride, phase_trace=None, paired_images=False):
    os.environ["RC_WEIGHTS_DIR"] = str(weights.resolve())
    policy = BCPolicy()
    policy.load()
    measurements = {phase: [] for phase in PHASES}
    transitions = {kind: {"events": 0, "full_rate_window_frames": 0, "subsampled_window_frames": 0}
                   for kind in ("close_target", "lift_phase_entry")}
    controls = {mode: {phase: [] for phase in PHASES}
                for mode in ("black", "temporal_shuffle", "episode_shuffle", "wrong_goal")}
    if paired_images and len(traces) < 2:
        raise ValueError("paired image controls require two distinct traces")
    for ordinal, trace in enumerate(traces):
        with np.load(trace) as data:
            if "phase" in data:
                phases = data["phase"]
            elif phase_trace is not None:
                with np.load(phase_trace / trace.name) as labels:
                    np.testing.assert_array_equal(data["state_hash"], labels["state_hash"])
                    phases = labels["phase"]
            else:
                raise ValueError(f"{trace}: phase labels required")
            if policy.uses_goal:
                raise ValueError("this audit expects a current-image BC checkpoint")
            images = data["imgs"]
            if paired_images:
                with np.load(traces[(ordinal + 1) % len(traces)]) as source:
                    if data["seed"][0] == source["seed"][0]:
                        raise ValueError("paired image controls require distinct seeds")
                    episode_images = source["imgs"]
                shuffle = np.random.default_rng(int(data["seed"][0])).permutation(len(images))
                permuted = np.empty(len(images), dtype=int)
                permuted[shuffle] = np.roll(shuffle, 1)
            steps = data["step"]
            grip = data["submitted_actions"][:, 6]
            for key, indices in (
                    ("close_target", np.flatnonzero((grip[1:] == 0) & (grip[:-1] > 0)) + 1),
                    ("lift_phase_entry", np.flatnonzero((phases[1:] == "lift") & (phases[:-1] != "lift")) + 1)):
                window = np.zeros(len(steps), dtype=bool)
                for index in indices:
                    window |= np.abs(steps - steps[index]) <= 2
                transitions[key]["events"] += len(indices)
                transitions[key]["full_rate_window_frames"] += int(window.sum())
                transitions[key]["subsampled_window_frames"] += int((window & (steps % stride == 0)).sum())
            for phase, step, image, prop, instruction, clean, sent in zip(
                    phases, steps, images, data["props"], data["instr"], data["acts"],
                    data["submitted_actions"], strict=True):
                features = prop[:6], prop[6], str(instruction)
                actions = policy.predict(image, *features)
                predicted = actions[0]
                pred = np.r_[predicted["values"], predicted["gripper"]]
                measurements[str(phase)].append((int(step) % stride == 0, clean, sent, pred))
                if paired_images and step % stride == 0:
                    normal = action_rows({"type": "action_chunk", "actions": actions})
                    other = episode_images[min(step, len(episode_images) - 1)]
                    sources = {"black": (np.zeros_like(image), None),
                               "temporal_shuffle": (images[permuted[step]], None),
                               "episode_shuffle": (other, None), "wrong_goal": (image, other)}
                    for mode, (current, goal) in sources.items():
                        alt = action_rows({"type": "action_chunk", "actions": policy.predict(current, *features, goal)})
                        controls[mode][str(phase)].append((float(np.abs(alt[:, :6] - normal[:, :6]).mean()),
                                                          float(np.mean(alt[:, 6] != normal[:, 6]))))
    report = {}
    for phase, rows in measurements.items():
        if not rows:
            report[phase] = {"frames": 0, "subsampled_frames": 0}
            continue
        selected = np.asarray([r[0] for r in rows])
        clean, sent, pred = [np.stack([r[i] for r in rows]) for i in (1, 2, 3)]
        error = np.abs(pred[:, :6] - clean[:, :6])
        report[phase] = {
            "frames": len(rows),
            "subsampled_frames": int(selected.sum()),
            "clean_abs_joint_p95_rad": np.percentile(np.abs(clean[:, :6]), 95, axis=0).tolist(),
            "clean_closed_rate": float(np.mean(clean[:, 6] == 0)),
            "clean_submitted_joint_mae_rad": float(np.abs(clean[:, :6] - sent[:, :6]).mean()),
            "val_joint_mae_rad": float(error.mean()),
            "val_subsampled_joint_mae_rad": float(error[selected].mean()) if selected.any() else None,
            "val_gripper_accuracy": float(np.mean(pred[:, 6] == clean[:, 6])),
        }
    return {
        "episodes": len(traces), "image_stride": stride, "phases": report, "transitions_pm2_steps": transitions,
        "phase_balanced_val_joint_mae_rad": float(np.mean([r["val_joint_mae_rad"] for r in report.values()
                                                          if r["frames"]])),
        **({"same_state_image_controls": {
            mode: {phase: {"matched_queries": len(rows), "joint_mae_rad": float(np.mean(rows, axis=0)[0]),
                           "gripper_disagreement_rate": float(np.mean(rows, axis=0)[1])}
                   for phase, rows in by_phase.items() if rows}
            for mode, by_phase in controls.items()
        }} if paired_images else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--phase-trace", type=Path, help="state-hash-matched headless audit labels")
    parser.add_argument("--paired-images", action="store_true", help="also compare same-state image controls")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    print(json.dumps(offline(args.traces, args.weights, args.stride, args.phase_trace, args.paired_images), indent=2))


if __name__ == "__main__":
    main()
