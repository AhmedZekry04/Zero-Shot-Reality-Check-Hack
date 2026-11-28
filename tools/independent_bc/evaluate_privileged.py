"""Simulator-only pose diagnostic. Runs with the same chunk adapter and motion guard as visual BC."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from policy.net import MAX_STEP
from policy.skills import MotionLimiter
from tools.independent_bc.evaluate_visual import rollout
from tools.independent_bc.replay import poses, read_trace, state, verify_engine
from tools.independent_bc.train import PrivilegedNet, features


class Diagnostic:
    def __init__(self, directory):
        cfg = json.loads((directory / "config.json").read_text())
        if cfg["arch"] != "diagnostic_privileged":
            raise ValueError("expected a privileged diagnostic checkpoint")
        weights = load_file(str(directory / "model.safetensors"))
        self.net = PrivilegedNet(len(weights["mean"])).eval()
        self.net.load_state_dict(weights)
        self.exec_steps = cfg["exec_steps"]

    def geometry(self, env):
        return poses(env)

    @torch.no_grad()
    def __call__(self, env, raw):
        if env.step_count == 0:
            self.motion = MotionLimiter()
        _, x = features(state(raw), self.geometry(env), env.spec.sentence())
        pred = self.net(torch.tensor(x[None], dtype=torch.float32))[0, :self.exec_steps].numpy()
        deltas = np.clip(pred[:, :6].astype(float), -1, 1) * MAX_STEP
        guarded = self.motion.guard_chunk(raw.joint_pos, raw.joint_vel, env.step_count, deltas, .5)
        return dict(type="action_chunk", actions=[dict(type="joint_delta", values=d.tolist(),
                    gripper=float(row[6] >= .5)) for d, row in zip(guarded, pred, strict=True)])


if __name__ == "__main__":
    verify_engine()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("trace", type=Path, nargs="+")
    args = p.parse_args()
    policy = Diagnostic(args.weights)
    for path in args.trace:
        print(json.dumps(rollout(policy, read_trace(path), simulator_callback=True)), flush=True)
