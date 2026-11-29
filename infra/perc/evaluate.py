"""Held-out accuracy of the learned wrist inventory vs the classical one (policy.topdown), on the same frames.

    modal run infra/perc/evaluate.py --data perc/data/heldout --weights perc/models/r34_a/weights --out eval.json

Per frame and visible ground-truth part: matched detection (nearest within 4 cm in xy), SKU, pose class,
position / axis / nut-yaw errors; per detection: whether it matched a real part. Not part of the policy.
"""
from __future__ import annotations

import pathlib

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/")
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"

image = (
    modal.Image.from_registry(POLICY_IMAGE)
    .dockerfile_commands("ENTRYPOINT []")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "OMP_NUM_THREADS": "4", "PYTHONPATH": "/submission"})
    .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "infra" / "perc", "/submission/infra/perc", ignore=["**/__pycache__", "pack"])
)
app = modal.App("perc-eval", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")

MATCH_XY = 0.04
VISIBLE_PX = 40


def _task_hints(row):
    kinds = {p["kind"] for p in row["parts"] if not p["name"].startswith("clutter")}
    prefer = "nut" if "nut" in kinds and "washer" not in kinds else "washer" if "washer" in kinds and "nut" not in kinds else None
    return prefer, "nut" in kinds


def _angle(a, b, signed):
    import numpy as np
    a = np.asarray(a, float) / max(np.linalg.norm(a), 1e-9)
    b = np.asarray(b, float) / max(np.linalg.norm(b), 1e-9)
    c = float(a @ b)
    if not signed:
        c = abs(c)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _match(gts, dets):
    """Greedy nearest-xy matching within MATCH_XY. Returns {gt index: det index}."""
    import numpy as np
    pairs = sorted((float(np.linalg.norm(np.asarray(d.position[:2]) - np.asarray(g["centre"][:2]))), i, j)
                   for i, g in enumerate(gts) for j, d in enumerate(dets))
    used_g, used_d, out = set(), set(), {}
    for dist, i, j in pairs:
        if dist > MATCH_XY:
            break
        if i in used_g or j in used_d:
            continue
        used_g.add(i)
        used_d.add(j)
        out[i] = j
    return out


def _records(row, dets, lean_heads, method):
    import math
    import numpy as np
    from policy.camera_geometry import project
    from policy.topdown import WORKSPACE

    cam = np.asarray(row["cam_rig"], float)
    gts, ignored = [], []
    (x0, x1), (y0, y1) = WORKSPACE
    for p, v in zip(row["parts"], row["vis"]):
        xy, ok = project(np.asarray(p["centre"], float), cam)
        inside = bool(ok)
        in_ws = x0 <= p["centre"][0] <= x1 and y0 <= p["centre"][1] <= y1
        (gts if v["px"] >= VISIBLE_PX and inside and in_ws else ignored).append(p)
    m = _match(gts, dets)
    # detections near an ignored (barely visible) part are neither true nor false positives
    near_ignored = {j for j, d in enumerate(dets) for p in ignored
                    if np.linalg.norm(np.asarray(d.position[:2]) - p["centre"][:2]) < MATCH_XY}
    recs = []
    for i, g in enumerate(gts):
        r = {"method": method, "task": row["task"], "view": row["view"], "sku": g["sku"], "kind": g["kind"],
             "pose": g["pose"], "clutter": g["name"].startswith("clutter"), "found": i in m}
        if i in m:
            d = dets[m[i]]
            r["det_sku"], r["det_pose"] = d.sku, d.pose
            err = np.asarray(d.position, float) - np.asarray(g["centre"], float)
            r["pos_mm"] = float(1000 * np.linalg.norm(err))
            r["xy_mm"] = float(1000 * np.linalg.norm(err[:2]))
            r["z_mm"] = float(1000 * err[2])
            if d.axis is not None:
                r["axis_deg"] = _angle(d.axis, g["axis"], signed=g["kind"] == "bolt")
            if g["kind"] == "nut" and g["pose"] == "flat" and d.yaw is not None and "yaw" in g:
                e = (d.yaw - g["yaw"] + math.pi / 6) % (math.pi / 3) - math.pi / 6
                r["yaw_deg"] = abs(math.degrees(e))
            if g["kind"] == "bolt" and g["pose"] == "leaning" and d.sku in lean_heads:
                # the lay-down skill's input: the head centre (gt: head top minus half the head height)
                from policy.topdown import BOLTS
                length = BOLTS[g["sku"]][1] / 1000
                ax = np.asarray(g["axis"], float)
                head_c = np.asarray(g["centre"], float) + ax * length / 2  # centre is mid tip..head top
                r["lean_head_mm"] = float(1000 * np.linalg.norm(np.asarray(lean_heads[d.sku][0]) - head_c))
        recs.append(r)
    matched = set(m.values())
    fps = [{"method": method, "task": row["task"], "view": row["view"], "fp": True, "det_sku": d.sku,
            "det_pose": d.pose} for j, d in enumerate(dets) if j not in matched and j not in near_ignored]
    return recs, fps, len(dets) - len(near_ignored & set(range(len(dets))) - matched)


def eval_shard(path: str, weights: str, cpu_latency: int = 0, env: str = "") -> dict:
    import os
    import sys
    import time
    from dataclasses import replace

    import cv2
    import numpy as np
    import torch

    sys.path.insert(0, "/submission")
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}"
    for kv in filter(None, env.split(",")):
        k, _, v = kv.partition("=")
        os.environ[k] = v
    from infra.perc.train import load_shards
    from policy import perc_net, topdown

    frames, rows = load_shards(str(pathlib.Path("/artifacts") / path))
    perc_net.load()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    recs, fps, lat = [], [], []
    for k, (f, row) in enumerate(zip(frames, rows)):
        rgb = cv2.cvtColor(cv2.imdecode(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        joints, fixture = row["joints"], row["fixture"]
        # learned
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        dets = perc_net.inventory(rgb, joints, fixture=fixture)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if k >= 3:
            lat.append(time.perf_counter() - t)
        heads = perc_net.leaning(dets, fixture)
        r, fp, _ = _records(row, dets, heads, "learned")
        recs += r
        fps += fp
        prefer, edge = _task_hints(row)
        dets_h = perc_net.inventory(rgb, joints, fixture=fixture, prefer=prefer)
        r, fp, _ = _records(row, dets_h, perc_net.leaning(dets_h, fixture), "learned+hint")
        recs += r
        fps += fp
        # classical, as the planner calls it during the survey (instruction-informed hints, lean tagging, sizes)
        base = topdown.inventory(rgb, joints, fixture=fixture, prefer=prefer, edge_nuts=edge)
        lean = topdown.leaning(base, fixture)
        for sku, l in lean.items():
            base = [replace(x, sku=sku, pose="leaning") if x is l[2] else x for x in base]
        base = topdown.assign_bolts(base)
        heads_b = {sku: l for sku, l in lean.items()}
        r, fp, _ = _records(row, base, heads_b, "classical")
        recs += r
        fps += fp
    cpu_lat = []
    if cpu_latency:
        perc_net._MODEL.update(net=None)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        net = perc_net.load()
        net.cpu()
        perc_net._MODEL["device"] = "cpu"
        torch.set_num_threads(4)
        for f, row in list(zip(frames, rows))[:cpu_latency]:
            rgb = cv2.cvtColor(cv2.imdecode(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            t = time.perf_counter()
            perc_net.inventory(rgb, row["joints"], fixture=row["fixture"])
            cpu_lat.append(time.perf_counter() - t)
    return {"path": path, "recs": recs, "fps": fps, "lat": lat, "cpu_lat": cpu_lat, "gpu": gpu, "frames": len(rows)}


eval_shard_gpu = app.function(gpu=["L4", "A10G", "L40S"], volumes={"/artifacts": artifacts}, timeout=3600, cpu=4,
                              memory=16000, max_containers=16, name="eval_shard")(eval_shard)
eval_shard_cpu = app.function(volumes={"/artifacts": artifacts}, timeout=3600, cpu=8, memory=16000, max_containers=64,
                              name="eval_shard_cpu")(eval_shard)


def summarize(results):
    import collections
    import numpy as np

    recs = [r for res in results for r in res["recs"]]
    fps = [r for res in results for r in res["fps"]]
    lines = []

    def stats(rs):
        n = len(rs)
        found = [r for r in rs if r["found"]]
        right = [r for r in found if r.get("det_sku") == r["sku"]]
        posed = [r for r in found if (r.get("det_pose") or "").replace("flat", "lying") == r["pose"].replace("flat", "lying")]
        def med(key, rr):
            v = [r[key] for r in rr if key in r]
            return (float(np.median(v)), float(np.percentile(v, 90))) if v else (float("nan"), float("nan"))
        return {"n": n, "found": len(found) / max(n, 1), "sku_ok": len(right) / max(n, 1),
                "pose_ok": len(posed) / max(len(found), 1), "xy": med("xy_mm", right), "pos": med("pos_mm", right),
                "axis": med("axis_deg", right), "yaw": med("yaw_deg", right), "lean_head": med("lean_head_mm", right)}

    out = {}
    for method in ("classical", "learned", "learned+hint"):
        mr = [r for r in recs if r["method"] == method]
        mf = [r for r in fps if r["method"] == method]
        groups = collections.defaultdict(list)
        for r in mr:
            groups[(r["sku"], r["pose"])].append(r)
            groups[("ALL task parts" if not r["clutter"] else "ALL clutter", "")].append(r)
            groups[("view:" + r["view"], "")].append(r)
        out[method] = {f"{k[0]} {k[1]}".strip(): stats(v) for k, v in sorted(groups.items())}
        tp = sum(1 for r in mr if r["found"] and r.get("det_sku") == r["sku"])
        out[method]["_precision"] = {"tp_sku": tp, "fp": len(mf), "wrong_sku": sum(1 for r in mr if r["found"] and r.get("det_sku") != r["sku"]),
                                     "precision": tp / max(tp + len(mf) + sum(1 for r in mr if r["found"] and r.get("det_sku") != r["sku"]), 1),
                                     "fp_by_sku": dict(collections.Counter(r["det_sku"] for r in mf).most_common(8))}
    for method in ("classical", "learned"):
        conf = collections.defaultdict(collections.Counter)
        for r in recs:
            if r["method"] == method and not r["clutter"]:
                conf[f'{r["sku"]} {r["pose"]}'][r.get("det_sku", "-") + ("/" + r["det_pose"] if r.get("det_pose") else "")] += 1
        out[method]["_confusion"] = {k: dict(v.most_common(4)) for k, v in sorted(conf.items())}
    lat = [x for res in results for x in res["lat"]]
    cpu = [x for res in results for x in res["cpu_lat"]]
    out["latency"] = {"gpu": sorted({res["gpu"] for res in results}), "gpu_median_s": float(np.median(lat)) if lat else None,
                      "gpu_p95_s": float(np.percentile(lat, 95)) if lat else None,
                      "cpu_median_s": float(np.median(cpu)) if cpu else None}
    keys = sorted(set(out["classical"]) | set(out["learned"]))
    lines.append(f"{'group':34s} {'n':>5s} | {'found':>5s} {'sku':>5s} {'pose':>5s} {'xy mm':>11s} {'axis deg':>11s} {'yaw':>9s} {'leanH':>9s} || learned")
    for k in keys:
        if k.startswith("_"):
            continue
        row = []
        for method in ("classical", "learned"):
            s = out[method].get(k)
            if s is None:
                row.append(" " * 60)
                continue
            row.append(f"{s['found']:5.2f} {s['sku_ok']:5.2f} {s['pose_ok']:5.2f} {s['xy'][0]:5.1f}/{s['xy'][1]:5.1f} "
                       f"{s['axis'][0]:5.1f}/{s['axis'][1]:5.1f} {s['yaw'][0]:4.1f}/{s['yaw'][1]:4.1f} {s['lean_head'][0]:4.1f}/{s['lean_head'][1]:4.1f}")
        n = (out["classical"].get(k) or out["learned"].get(k))["n"]
        lines.append(f"{k:34s} {n:5d} | {row[0]} || {row[1]}")
    for method in ("classical", "learned", "learned+hint"):
        lines.append(f"{method}: {out[method]['_precision']}")
    for k in keys:
        if k.startswith(("nut_m36", "washer_m33")):
            s = out["learned+hint"].get(k)
            if s:
                lines.append(f"learned+hint {k}: found {s['found']:.2f} sku {s['sku_ok']:.2f}")
    for method in ("classical", "learned"):
        lines.append(f"-- {method} confusion (task parts: gt -> detections)")
        for k, v in out[method]["_confusion"].items():
            lines.append(f"   {k:28s} {v}")
    lines.append(f"latency: {out['latency']}")
    return out, "\n".join(lines)


@app.local_entrypoint()
def main(data: str = "perc/data/heldout", weights: str = "perc/models/r34_a/weights", out: str = "",
         cpu_latency: int = 0, limit: int = 0, cpu: bool = False, env: str = ""):
    import json
    paths = sorted(e.path for e in artifacts.listdir(data) if e.path.endswith(".npz"))
    paths = paths[:limit] if limit else paths
    jobs = [(p, weights, cpu_latency if i == 0 else 0, env) for i, p in enumerate(paths)]
    fn = eval_shard_cpu if cpu else eval_shard_gpu
    results = [r for r in fn.starmap(jobs, return_exceptions=True) if isinstance(r, dict)]
    print(f"{len(results)}/{len(paths)} shards evaluated")
    summary, text = summarize(results)
    print(text)
    if out:
        pathlib.Path(out).write_text(json.dumps({"summary": summary, "results": results}))
        print("wrote", out)
