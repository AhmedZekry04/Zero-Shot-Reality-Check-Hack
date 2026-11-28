"""Run PR #9's fixed-bench calibrator on permitted reset inputs. Use its checkout on PYTHONPATH."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from policy.camera_geometry import calibrated_rig
from policy.side_calibration import SideCalibrator


def estimate(weights, paths):
    cv2.setNumThreads(1)
    bank = SideCalibrator(weights)
    result = {}
    for path in paths:
        with np.load(path) as data:
            rgb = data["imgs"][0]
            wrist, left, right = np.split(rgb, 3, axis=-1)
            joints = data["states"][0, :6]
        delta, counts = bank.estimate([left, wrist, right])
        result[path.stem] = dict(side_rig=calibrated_rig(joints, delta)[[0, 2]].tolist(), inliers=counts)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("archives", type=Path, nargs="+")
    a = p.parse_args()
    print(json.dumps(estimate(a.weights, a.archives), indent=2))
