"""CPU audit of recorder-backed LeRobot absolute-action trajectories."""

import argparse
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from smolvla.abs_adapter import AbsoluteUR12eSmolVLA


def lookahead_joint_targets(actions, steps):
    if steps < 0:
        raise ValueError("lookahead must be nonnegative")
    shifted = actions.copy()
    indices = np.minimum(np.arange(len(actions)) + steps, len(actions) - 1)
    shifted[:, :6] = actions[indices, :6]
    return shifted


def replay(env, seed, actions, measured, prefix, lookahead=0):
    from rc_engine.schema import JointDelta

    env.render = False
    obs = env.reset(seed, {"profile": "public"})
    np.testing.assert_allclose(obs.joint_pos, measured[0], atol=1e-6, rtol=0)
    policy = AbsoluteUR12eSmolVLA()
    policy.policy = Mock()
    policy.memo = policy.episode = None
    targets = lookahead_joint_targets(actions, lookahead)
    policy.predict = lambda _, __, step: policy.format_prediction(torch.from_numpy(targets[step:step + policy.prefix]))
    trace, target_errors = [], []
    tool = env.model.body("tool0").id
    peak_speed = 0.0
    with patch("smolvla.policy.image_tensor"):
        for step in range(0, len(actions), prefix):
            policy.prefix = min(prefix, len(actions) - step)
            chunk = policy.act({"episode_id": str(seed), "step": step, "instruction": "",
                                "proprio": {"joint_pos": obs.joint_pos.tolist(), "gripper": obs.gripper},
                                "images": dict.fromkeys(("wrist", "left", "right"), "")})
            target_errors.append(np.max(np.abs(env.target - policy.target)))
            for action in chunk["actions"]:
                result = env.step(JointDelta(tuple(action["values"]), action["gripper"]))
                obs = result.obs
                trace.append(obs.joint_pos.copy())
                peak_speed = max(peak_speed, float(np.linalg.norm(env.data.cvel[tool][3:])))
                if result.done:
                    break
            if result.done:
                break
    error = np.asarray(trace) - actions[:len(trace), :6]
    aligned = min(len(trace), len(measured) - 1)
    executed_error = np.asarray(trace[:aligned]) - measured[1:aligned + 1, :6]
    return {"seed": seed, "lookahead": lookahead, "steps": len(trace), "success": result.success, "score": result.score,
            "doneness": result.doneness, "protective_stop": result.limits.get("protective_stop"),
            "peak_control_sample_flange_speed_m_s": peak_speed,
            "tracking_rmse_rad": float(np.sqrt(np.mean(error ** 2))),
            "tracking_max_rad": float(np.max(np.abs(error))),
            "recorded_measured_rmse_rad": float(np.sqrt(np.mean(executed_error ** 2))) if aligned else None,
            "persistent_target_max_error_rad": float(max(target_errors))}


def main():
    import pyarrow.parquet as pq
    from tools.training_sim import TrainingEnv, engine_revision, load_profile, load_tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("task_pack", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--prefix", type=int, default=8, choices=range(1, 17))
    parser.add_argument("--lookahead", type=int, default=0)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    if receipt["engine_revision"] != engine_revision() or receipt["protective_stops"] or receipt["extra_distractors"]:
        raise ValueError("expected this engine revision and a stop-free shard without extra distractors")
    variant = receipt["variant"]
    if not variant.startswith("train_"):
        raise ValueError("expected a training task")
    env = TrainingEnv(load_tasks(args.task_pack)[variant], load_profile(args.profile))
    env.enforce_safety_stop = True
    rows = pq.read_table(args.parquet, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pydict()
    episode_indices = np.asarray(rows["episode_index"])
    successful = [item for item in receipt["episodes"] if item["success"]]
    if set(episode_indices) != {item["episode_index"] for item in successful}:
        raise ValueError("shard rows and successful receipt episodes do not match")
    for item in successful:
        seed = item["seed"]
        if seed in range(9000, 9004):
            raise ValueError("benchmark seed in train shard")
        mask = episode_indices == item["episode_index"]
        np.testing.assert_array_equal(np.asarray(rows["frame_index"])[mask], np.arange(item["steps"]))
        state = np.asarray(rows["observation.state"], dtype=np.float32)[mask]
        absolute = np.asarray(rows["action"], dtype=np.float32)[mask]
        report = replay(env, seed, absolute, state[:, :6], args.prefix, args.lookahead)
        print(json.dumps({"task": variant, **report, "recorded_success": item["success"],
                          "recorded_score": item["score"]}), flush=True)


if __name__ == "__main__":
    main()
