"""Held-out accuracy of the in-hand v2 model near the seat (the servo's pause region). Not part of the policy.

    PYTHONPATH=. modal run infra/perc/evaluate_held2.py --data ... --weights perc/models/held2_s/weights --seat-table ...
"""
from __future__ import annotations

import pathlib

import modal

from infra.perc.train import image, load_shards  # noqa: F401

app = modal.App("perc-eval-held2", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


@app.function(cpu=8, memory=32000, timeout=3600, volumes={"/artifacts": artifacts})
def evaluate(data: str, weights: str, seat_table: str) -> dict:
    import json
    import os
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, "/submission")
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}"
    os.environ["ZS_PERC_HELD2_DIR"] = "perc_held2"
    from policy import perc_net
    from policy.camera_geometry import camera_rig

    frames, rows = [], []
    for d in data.split(","):
        f, r = load_shards(f"/artifacts/{d}")
        frames += f
        rows += r
    table = json.loads((pathlib.Path("/artifacts") / seat_table).read_text()) if seat_table else {}
    episodes = sorted({(r["task"], r["seed"]) for r in rows})
    rng = np.random.default_rng(0)
    val_eps = {e for e in episodes if rng.random() < 0.1} or {episodes[-1]}
    out = []
    for f, r in zip(frames, rows):
        if (r["task"], r["seed"]) not in val_eps or not r.get("seat") or r["seat"]["kind"] not in ("hole_vertical", "hex_pocket"):
            continue
        ref = np.asarray(r["tip"] if "tip" in r else r["centre"], float)
        seat = np.asarray(r["seat"]["point"], float)
        dz, dxy = ref[2] - seat[2], float(np.linalg.norm(ref[:2] - seat[:2]))
        if not (0.0 < dz < 0.08 and dxy < 0.02):
            continue  # only the servo's region: part above its own seat
        rgb = cv2.cvtColor(cv2.imdecode(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pts = perc_net.held2_points(rgb, r["joints"])
        key = "tip" if "tip" in r else "ring"
        p, sc = pts[key]
        seats = pts["seats"]
        rec = {"kind": r["kind"], "sku": r["sku"], "dz": dz, "part_err": 1000 * float(np.linalg.norm(p - ref)),
               "part_xy_err": 1000 * float(np.linalg.norm(p[:2] - ref[:2]))}
        if seats:
            s_est = min(seats, key=lambda c: np.linalg.norm(c[0][:2] - seat[:2]))[0]
            rec["seat_xy_err"] = 1000 * float(np.linalg.norm(s_est[:2] - seat[:2]))
            rec["rel_err"] = 1000 * float(np.linalg.norm((p[:2] - s_est[:2]) - (ref[:2] - seat[:2])))
        if r["kind"] == "nut" and "yaw" in r:
            import math
            e = (pts["nut_yaw"] - r["yaw"] + math.pi / 6) % (math.pi / 3) - math.pi / 6
            rec["yaw_err"] = abs(math.degrees(e))
        out.append(rec)
    return {"rows": out}


@app.local_entrypoint()
def main(data: str = "perc/data/held2/a,perc/data/held2/b,perc/data/held2/c,perc/data/held2/d",
         weights: str = "perc/models/held2_s/weights", seat_table: str = "perc/data/held2/seats.json"):
    import numpy as np
    rows = evaluate.remote(data, weights, seat_table)["rows"]
    for kind in ("bolt", "nut", "washer"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        def q(k):
            v = [r[k] for r in rs if k in r]
            return f"{np.median(v):.2f}/{np.percentile(v, 90):.2f} (n={len(v)})" if v else "-"
        print(f"{kind:7s} part xy {q('part_xy_err')}  part 3D {q('part_err')}  seat xy {q('seat_xy_err')}  "
              f"part-vs-seat xy {q('rel_err')}  yaw {q('yaw_err')}")
