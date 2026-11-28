"""Replay one successful expert trace through BCPolicy.act and the shared evaluator."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from policy.bc import BCPolicy, weights_dir
from policy.net import CAMS, IMG_H, IMG_W


def action(row):
    return {"type": "joint_delta", "values": row[:6].tolist(), "gripper": float(row[6])}


class RecordedBCPolicy(BCPolicy):
    safety_guard = False

    def load(self):
        with np.load(weights_dir() / "trace.npz") as trace:
            self.actions = trace["submitted_actions"]
        self.uses_goal = False

    def act(self, obs):
        self.index = obs["step"]
        return super().act(obs)

    def predict(self, frames, joints, gripper, instruction, goal_frames=None):
        return [action(self.actions[self.index])]


def measured(obs):
    prop = obs["proprio"]
    return np.r_[prop["joint_pos"], prop["gripper"], prop["joint_vel"], prop["ee_pos"], prop["ee_quat"]]


def pixels(obs):
    import base64
    import io

    from PIL import Image

    return np.concatenate([
        np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["images"][cam]))).convert("RGB")
                   .resize((IMG_W, IMG_H), Image.BILINEAR))
        for cam in CAMS
    ], axis=2)


def check_step(data, step, submitted, before, after):
    assert submitted == action(data["submitted_actions"][step]), f"submitted action at step {step}"
    np.testing.assert_array_equal(measured(before["observation"]), data["pre_state"][step])
    np.testing.assert_array_equal(measured(after["observation"]), data["post_state"][step])
    if "imgs" in data:
        np.testing.assert_array_equal(pixels(before["observation"]), data["imgs"][step])
    np.testing.assert_array_equal(before["simulator_state"]["target"], data["target_before"][step])
    np.testing.assert_array_equal(
        np.asarray(after["simulator_state"]["target"]) - data["target_before"][step],
        data["applied_target_delta"][step],
    )
    assert after["info"]["state_hash"] == data["state_hash"][step], f"state hash at step {step}"
    assert after["info"]["applied"] == 1 and after["step"] == step + 1
    assert after["score"] == data["score"][step], f"score at step {step}"
    assert after["done"] == data["terminal"][step], f"terminal flag at step {step}"


def sdk_command(repo, entry):
    code = ("import sys; "
            f"sys.path[:0] = {[str(repo), str(repo / 'rc_sdk')]!r}; "
            "from rc_sdk.server import main; main()")
    return [sys.executable, "-I", "-c", code, "--policy", entry]


@contextmanager
def replay_repo(repo, trace):
    import shutil

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(repo / "policy", root / "policy", ignore=shutil.ignore_patterns("__pycache__"))
        (root / "tools/audit").mkdir(parents=True)
        shutil.copyfile(__file__, root / "tools/audit/oracle_replay.py")
        shutil.copyfile(trace, root / "trace.npz")
        manifest = json.loads((repo / "manifest.json").read_text())
        manifest["entry_point"] = "tools.audit.oracle_replay:RecordedBCPolicy"
        (root / "manifest.json").write_text(json.dumps(manifest))
        yield root


def replay(engine_url, trace, log_dir, *, sdk=False, max_steps=1200, policy_port=8080):
    from rc_runner.engine_client import EngineClient

    from infra.eval import evaluate
    from infra.suite import ROOT

    with np.load(trace) as archive:
        data = {key: archive[key] for key in archive.files}
    if set(data["outcome"]) != {"success"} or set(data["end_reason"]) != {"success_hold"}:
        raise ValueError("replay requires a successful single-episode expert trace")
    checked = 0

    class CheckingEngine(EngineClient):
        def reset(self, *args, **kwargs):
            self.payload = super().reset(*args, **kwargs)
            return self.payload

        def step(self, episode_id, step, action, **kwargs):
            nonlocal checked
            response = super().step(episode_id, step, action, **kwargs)
            check_step(data, step, action, self.payload, response)
            self.payload = response
            checked += 1
            return response

    with replay_repo(ROOT, trace) as repo:
        command = sdk_command(ROOT, "tools.audit.oracle_replay:RecordedBCPolicy") if sdk else None
        if sdk:
            # The SDK needs the repo's package path; the policy loads its trace from weights.
            command += ["--manifest", str(repo / "manifest.json")]
        report = evaluate(engine_url, repo, repo, [str(data["task"][0])], [int(data["seed"][0])],
                          log_dir, max_steps, engine_factory=CheckingEngine, policy_command=command,
                          policy_port=policy_port)
    row, = report["episodes"]
    assert row["success"] and not row["failure_code"] and not row["end_reason"], row
    assert not row["clamps"] and not row["held"], row
    assert checked == row["steps"] == len(data["step"]), row
    assert row["score"] == data["score"][-1], row
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--engine-url", default="http://127.0.0.1:8090")
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--policy-port", type=int, default=8080)
    parser.add_argument("--sdk", action="store_true", help="use local SDK HTTP wrapper instead of pinned rc_runtime")
    args = parser.parse_args()
    print(json.dumps(replay(args.engine_url, args.trace, args.log_dir, sdk=args.sdk, max_steps=args.max_steps,
                            policy_port=args.policy_port)))


if __name__ == "__main__":
    main()
