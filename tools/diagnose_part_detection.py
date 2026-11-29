"""Attribute fresh-seed HOME misses to heatmap, confidence and reconstruction stages."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from infra.suite import MOCK, PUBLIC
from policy.camera_geometry import CAMERAS, calibrated_rig, project, triangulate
from policy.keypoints import reconstruct
from policy.pose_estimator import PoseEstimator
from policy.side_calibration import SIZE, SideCalibrator


def side_failure(xy, scores, cams):
    points = []
    for i in range(3):
        weights = scores[[0, 2], i]
        if min(weights) < 0.25:
            return "low_center_confidence" if i == 0 else "low_endpoint_confidence"
        rays = xy[[0, 2], i]
        p = triangulate(rays, cams[[0, 2]], weights)
        if p is None:
            return "degenerate_center" if i == 0 else "degenerate_endpoint"
        if max(np.linalg.norm(project(p, c)[0] - ray)
               for c, ray in zip(cams[[0, 2]], rays, strict=True)) > 0.06:
            return "center_reprojection" if i == 0 else "endpoint_reprojection"
        points.append(p)
    if np.linalg.norm(points[2] - points[1]) < 0.008:
        return "collapsed_axis"
    return "below_final_0.5" if float(scores[[0, 2]].min()) < 0.5 else "detected"


def diagnose(cache, weights):
    detector = PoseEstimator(weights, device="cpu")
    side = SideCalibrator(weights)
    result = defaultdict(lambda: defaultdict(Counter))
    for task in PUBLIC + MOCK:
        for path in sorted((cache / task).glob("*.npz")):
            with np.load(path) as d:
                frames, joints, labels, truth = (d[k] for k in ("frames", "joints", "names", "xyz"))
            cameras = calibrated_rig(joints, side.estimate(frames)[0])
            xy, scores, _ = detector.landmarks(frames)
            for name, xyz in zip(labels, truth, strict=True):
                kind = name.split("_")[0]
                counter = result[kind]
                k = detector.part_ids.index(name)
                failure = side_failure(xy[:, k], scores[:, k], cameras)
                counter["stages"][failure] += 1
                for j, view in enumerate(CAMERAS):
                    c = counter[view]
                    uv, inside = project(xyz, cameras[j])
                    distances = np.linalg.norm((xy[j, :, 0] - uv) * SIZE, axis=1)
                    c["total"] += 1
                    if not inside:
                        c["outside"] += 1
                        continue
                    rivals = [i for i, sku in enumerate(detector.part_ids)
                              if i != k and sku.startswith(kind + "_")]
                    if distances[k] <= 5:
                        c["center_within_5px"] += 1
                        if scores[j, k, 0] < 0.25:
                            c["localized_below_0.25"] += 1
                    elif any(distances[i] <= 5 and scores[j, i, 0] >= 0.25 for i in rivals):
                        c["wrong_size_within_5px"] += 1
                    else:
                        c["no_same_kind_center_within_5px"] += 1
                for label, goal in (("side", True), ("all", False)):
                    p, xyz_pred, _ = reconstruct(xy, scores, cameras, goal=goal)
                    for threshold in (0.25, 0.5):
                        trials = counter[f"{label}_{threshold}"]
                        if p[k] >= threshold:
                            trials["detected"] += 1
                            trials["within_20mm"] += int(np.linalg.norm(xyz_pred[k] - xyz) <= 0.02)
        print(f"Diagnosed {task}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    result = diagnose(args.cache, args.weights)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
