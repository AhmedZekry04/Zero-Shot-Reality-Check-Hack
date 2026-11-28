"""Drive the real simulated plant using predictions from recorded expert observations at each chunk start."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from policy.bc import BCPolicy
from policy.net import MAX_STEP
from policy.skills import MotionLimiter
from tools.independent_bc.evaluate_privileged import Diagnostic
from tools.independent_bc.evaluate_visual import rollout
from tools.independent_bc.replay import read_trace, verify_engine
from tools.independent_bc.train import features


def teacher_rollout(weights, path, prepared):
    cfg = json.loads((weights / "config.json").read_text())
    privileged = cfg["arch"] == "diagnostic_privileged"
    if privileged:
        model = Diagnostic(weights)
    else:
        os.environ["RC_WEIGHTS_DIR"] = str(weights)
        model = BCPolicy()
        model.load()
    with np.load(prepared) as archive:
        data = dict(archive)
    d = read_trace(path)
    np.testing.assert_array_equal(d["pre_state"], data["states"])
    np.testing.assert_array_equal(d["seed"], data["eps"])
    guard = MotionLimiter()

    @torch.inference_mode()
    def act(env, raw):
        i = env.step_count
        s, instr = data["states"][i], data["instr"][i]
        if privileged:
            _, x = features(s, data["poses"][i], instr)
            y = model.net(torch.tensor(x[None], dtype=torch.float32))[0, :model.exec_steps].numpy()
            actions = [dict(type="joint_delta", values=np.clip(row[:6].astype(float), -1, 1)*MAX_STEP,
                            gripper=float(row[6] >= .5)) for row in y]
        else:
            actions = model.predict(data["imgs"][i], s[:6], s[6], instr)
        actions = actions[:len(d["step"]) - i]
        deltas = guard.guard_chunk(raw.joint_pos, raw.joint_vel, i, [a["values"] for a in actions], .50)
        for action, delta in zip(actions, deltas, strict=True):
            action["values"] = delta.tolist()
        return dict(type="action_chunk", actions=actions)

    return rollout(act, d, simulator_callback=True, stop_at_trace_end=True)


if __name__ == "__main__":
    verify_engine()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("trace", type=Path)
    a = p.parse_args()
    print(json.dumps(teacher_rollout(a.weights, a.trace, a.prepared)), flush=True)
