"""Measure expert-input prediction, recorded-input replay, and autonomous control on paired starts."""
import argparse
import json
import os
from pathlib import Path

import torch

from policy.bc import BCPolicy
from policy.net import MAX_STEP
from tools.independent_bc.evaluate_privileged import Diagnostic
from tools.independent_bc.evaluate_visual import rollout
from tools.independent_bc.replay import read_trace, verify_engine
from tools.independent_bc.teacher_rollout import teacher_rollout
from tools.independent_bc.train import load, metrics, predict


@torch.inference_mode()
def evaluate(weights, prepared_dir, paths):
    cfg = json.loads((weights / "config.json").read_text())
    privileged = cfg["arch"] == "diagnostic_privileged"
    if privileged:
        policy = Diagnostic(weights)
    else:
        os.environ["RC_WEIGHTS_DIR"] = str(weights)
        policy = BCPolicy()
        policy.load()
    device = next(policy.net.parameters()).device
    for path in paths:
        prepared = prepared_dir / path.name
        d = read_trace(path)
        x, y, seeds = load([prepared], "privileged" if privileged else "visual", cfg["label"], device)
        if seeds != [int(d["seed"][0])]:
            raise ValueError(f"{path}: mismatched prepared seed")
        if not privileged and tuple(reversed(x[0].shape[1:3])) != policy.bc_image_size:
            raise ValueError(f"{path}: prepared and serving image resolutions differ")
        first = predict(policy.net, x, slice(0, 1))[0, 0]
        fit = metrics(policy.net, x, y)
        fit["initial_arm_mae_mrad"] = float((first[:6].clamp(-1, 1) - y[0, 0, :6]).abs().mean() * MAX_STEP * 1000)
        fit["first_gripper_target"] = float(first[6] >= .5)
        live = rollout(policy, d, simulator_callback=privileged)
        teacher = teacher_rollout(weights, path, prepared)
        yield dict(seed=seeds[0], object=d["object_kind"].item(), expert_steps=len(d["step"]),
                   expert_score=float(d["score"][-1]), fit=fit, live=live, teacher=teacher)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--prepared-dir", type=Path, required=True)
    p.add_argument("trace", type=Path, nargs="+")
    a = p.parse_args()
    verify_engine()
    for row in evaluate(a.weights, a.prepared_dir, a.trace):
        print(json.dumps(row), flush=True)
