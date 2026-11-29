"""Evaluate survey geometry on held-out replay frames. Run once per weights directory."""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from policy import perc_net, topdown
from policy.camera_geometry import project
from policy.topdown import WORKSPACE


def measure(shards, classical=False):
    xy_errors, bolt_axis, nut_yaw, lean_head, lat = [], [], [], [], []
    true_count = located = found = posed = false_pos = frames = 0
    for shard in sorted(shards.glob("shard_*.npz")):
        with np.load(shard) as d:
            rows = json.loads(bytes(d["labels"]))
            blobs = np.split(d["jpeg"], np.cumsum(d["lengths"])[:-1])
        for row, jpeg in zip(rows, blobs, strict=True):
            rgb = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            fixture = row["fixture"]
            t0 = time.perf_counter()
            if classical:
                ds = topdown.inventory(rgb, row["joints"], fixture=fixture)
                heads = topdown.leaning(ds, fixture)
                for sku, (_, _, det) in heads.items():
                    ds = [replace(d, sku=sku, pose="leaning") if d is det else d for d in ds]
                ds = topdown.assign_bolts(ds)
            else:
                ds = perc_net.inventory(rgb, row["joints"], fixture=fixture)
                heads = perc_net.leaning(ds, fixture)
            if frames >= 3:
                lat.append(1e3 * (time.perf_counter() - t0))
            frames += 1
            gs, ignored = [], []
            for g, v in zip(row["parts"], row["vis"], strict=True):
                xyz = np.array(g["centre"])
                xy, ok = project(xyz, np.asarray(row["cam_rig"]))
                if (v["px"] >= 40 and ok and np.all((xy >= 0) & (xy < 1)) and
                        all(lo <= u <= hi for u, (lo, hi) in zip(xyz[:2], WORKSPACE))):
                    gs.append(g)
                else:
                    ignored.append(g)
            true_count += sum(not g["name"].startswith("clutter") for g in gs)
            cost = np.array([[np.linalg.norm(np.asarray(d.position[:2]) - g["centre"][:2])
                              for d in ds] for g in gs]).reshape(len(gs), len(ds))
            gi, di = linear_sum_assignment(np.where(cost <= .04, cost, 1.))
            matches = {j for i, j in zip(gi, di) if cost[i, j] <= .04}
            false_pos += sum(j not in matches and not any(
                np.linalg.norm(np.asarray(d.position[:2]) - g["centre"][:2]) <= .04 for g in ignored)
                for j, d in enumerate(ds))
            for i, j in zip(gi, di):
                g, d = gs[i], ds[j]
                if cost[i, j] > .04 or g["name"].startswith("clutter"):
                    continue
                located += 1
                if d.sku != g["sku"]:
                    continue
                found += 1
                posed += d.pose == g["pose"]
                xy_errors.append(1000 * cost[i, j])
                if g["kind"] == "bolt" and d.axis is not None:
                    axis = np.asarray(d.axis) / np.linalg.norm(d.axis)
                    bolt_axis.append(np.degrees(np.arccos(np.clip(axis @ g["axis"], -1., 1.))))
                    if g["pose"] == "leaning" and d.sku in heads and heads[d.sku][2].sku == d.sku:
                        target = np.asarray(g["centre"]) + .0005 * topdown.BOLTS[d.sku][1] * np.asarray(g["axis"])
                        lean_head.append(1000 * np.linalg.norm(heads[d.sku][0] - target))
                if g["kind"] == "nut" and g["pose"] == "flat" and d.yaw is not None:
                    nut_yaw.append(abs((np.degrees(d.yaw - g["yaw"]) + 30) % 60 - 30))
    def percentiles(a):
        return np.percentile(a, [50, 90]).tolist() if len(a) else None
    return dict(frames=frames, visible_task_parts=true_count, located=located, matched_sku=found,
                matched_sku_pose=posed, false_pos=false_pos, latency_ms=percentiles(lat),
                xy_mm=percentiles(xy_errors), bolt_axis_deg=percentiles(bolt_axis),
                nut_yaw_deg=percentiles(nut_yaw), lean_head_mm=percentiles(lean_head))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", type=Path)
    parser.add_argument("--classical", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(measure(args.shards, args.classical)))
