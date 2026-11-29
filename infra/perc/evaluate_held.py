"""Held-out accuracy of the in-hand bolt model (policy.perc_net.held_points / measure_carried_bolt).

Uses the same episode split as infra/perc/train_held.py (10% of episodes, rng seed 0), reports tip/head errors split
into horizontal (xy) and vertical (z), by height of the tip above the table, and the acceptance rate of
measure_carried_bolt's checks. Not part of the policy.

    PYTHONPATH=. modal run infra/perc/evaluate_held.py --data perc/data/held/a,perc/data/held/b --weights perc/final/weights
"""
from __future__ import annotations

import pathlib

import modal

from infra.perc.train import image, load_shards  # noqa: F401

app = modal.App("perc-eval-held", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


@app.function(gpu=["L4", "A10G", "L40S", "A100-40GB"], cpu=8, memory=32000, timeout=3600, volumes={"/artifacts": artifacts})
def evaluate(data: str, weights: str, split: str = "val") -> dict:
    import os
    import sys
    import time

    import cv2
    import numpy as np

    sys.path.insert(0, "/submission")
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}"
    from policy import perc_net
    from policy.perc_net import BOLT_SPAN_M, held_points
    from policy.skills import palm_kinematics

    frames, rows = [], []
    for d in data.split(","):
        f, r = load_shards(f"/artifacts/{d}")
        frames += f
        rows += r
    episodes = sorted({(r["task"], r["seed"]) for r in rows})
    rng = np.random.default_rng(0)
    val_eps = {e for e in episodes if rng.random() < 0.1} or {episodes[-1]}
    idx = [i for i, r in enumerate(rows) if ((r["task"], r["seed"]) in val_eps) == (split == "val")]
    perc_net.load_held()
    out, lat = [], []
    for i in idx:
        r = rows[i]
        rgb = cv2.cvtColor(cv2.imdecode(frames[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        t = time.perf_counter()
        tip, head, scores = held_points(rgb, r["joints"])
        lat.append(time.perf_counter() - t)
        gt_tip, gt_head = np.asarray(r["tip"]), np.asarray(r["head"])
        span = float(np.linalg.norm(head - tip))
        palm = palm_kinematics(np.asarray(r["joints"], float))[0]
        accepted = (min(scores) >= 0.3 and abs(span - BOLT_SPAN_M[r["sku"]]) <= 0.015
                    and max(np.linalg.norm(tip - palm), np.linalg.norm(head - palm)) <= 0.30)
        # what the planner needs: the carried centre relative to the palm (axis tilt from tip/head)
        gt_axis = (gt_head - gt_tip) / np.linalg.norm(gt_head - gt_tip)
        ax = (head - tip) / max(span, 1e-9)
        out.append({"sku": r["sku"], "task": r["task"], "h": float(gt_tip[2] + 0.187),
                    "tip_xy": 1000 * float(np.linalg.norm(tip[:2] - gt_tip[:2])), "tip_z": 1000 * float(tip[2] - gt_tip[2]),
                    "head_xy": 1000 * float(np.linalg.norm(head[:2] - gt_head[:2])), "head_z": 1000 * float(head[2] - gt_head[2]),
                    "centre_xyz": 1000 * float(np.linalg.norm(0.5 * (tip + head) - 0.5 * (gt_tip + gt_head))),
                    "tilt_err_deg": float(np.degrees(np.arccos(np.clip(ax @ gt_axis, -1, 1)))),
                    "gt_tilt_deg": float(np.degrees(np.arccos(abs(gt_axis[2])))), "accepted": bool(accepted)})
    return {"rows": out, "lat": lat, "episodes": len(val_eps), "frames": len(idx)}


@app.local_entrypoint()
def main(data: str = "perc/data/held/a,perc/data/held/b", weights: str = "perc/final/weights", out: str = ""):
    import json

    import numpy as np

    res = evaluate.remote(data, weights)
    rows = res["rows"]
    print(f"{res['frames']} held-out frames from {res['episodes']} episodes; latency median "
          f"{1000 * np.median(res['lat']):.1f} ms")

    def line(name, rs):
        if not rs:
            return
        q = lambda k: f"{np.median([r[k] for r in rs]):5.2f}/{np.percentile([r[k] for r in rs], 90):5.2f}"
        qa = lambda k: f"{np.median([abs(r[k]) for r in rs]):5.2f}/{np.percentile([abs(r[k]) for r in rs], 90):5.2f}"
        print(f"{name:34s} n={len(rs):5d} tip xy {q('tip_xy')} |z| {qa('tip_z')} (bias {np.mean([r['tip_z'] for r in rs]):+.2f})  "
              f"head xy {q('head_xy')} |z| {qa('head_z')}  centre3D {q('centre_xyz')}  tilt err {q('tilt_err_deg')} deg  "
              f"accepted {np.mean([r['accepted'] for r in rs]):.3f}")
    line("all", rows)
    for sku in sorted({r["sku"] for r in rows}):
        line(sku, [r for r in rows if r["sku"] == sku])
    for lo, hi in ((0.0, 0.06), (0.06, 0.15), (0.15, 1.0)):
        line(f"tip {100 * lo:.0f}-{100 * hi:.0f} cm above table", [r for r in rows if lo <= r["h"] < hi])
    line("accepted only", [r for r in rows if r["accepted"]])
    print(f"gt tilt in hand: median {np.median([r['gt_tilt_deg'] for r in rows]):.1f} deg, "
          f"p90 {np.percentile([r['gt_tilt_deg'] for r in rows], 90):.1f}")
    if out:
        pathlib.Path(out).write_text(json.dumps(res))
