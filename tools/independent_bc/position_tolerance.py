"""Private diagnostic of persistent world-axis errors in the frozen object's XYZ input."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.independent_bc.evaluate_privileged import Diagnostic
from tools.independent_bc.evaluate_visual import rollout
from tools.independent_bc.replay import read_trace, verify_engine


class BiasedPosition(Diagnostic):
    def geometry(self, env):
        geometry = super().geometry(env)
        geometry[:3] += self.bias_m
        return geometry


def sweep(weights, path, magnitudes):
    verify_engine()
    policy = BiasedPosition(weights)
    trace = read_trace(path)
    if trace["object_kind"].item() != "washer":
        raise ValueError("expected a held-out washer")
    cfg = json.loads((weights / "config.json").read_text())
    if (
        int(trace["seed"][0]) not in cfg["heldout_seeds"]
        or not cfg["safety_guard"]
        or cfg["flange_speed_cap"] != 0.5
    ):
        raise ValueError("wrong split or guard settings")
    for mm in magnitudes:
        for axis, direction in enumerate(np.eye(3)):
            for sign in (-1, 1):
                if mm == 0 and (axis != 0 or sign > 0):
                    continue
                policy.bias_m = sign * direction * mm / 1000
                row = rollout(policy, trace, simulator_callback=True)
                yield dict(mm=mm, axis="xyz"[axis], sign=sign, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--mm", type=float, nargs="+", default=[0, 1, 2, 5, 10, 20])
    p.add_argument("trace", type=Path)
    args = p.parse_args()
    for row in sweep(args.weights, args.trace, args.mm):
        print(json.dumps(row), flush=True)
