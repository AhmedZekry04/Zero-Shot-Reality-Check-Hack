"""Real-arm sanity check: run the learned wrist inventory on frames of the official real teleop dataset.

Downloads w3joe/reality-check-dataset (revision v3.0: wrist videos + joint states), picks per episode the first frame
(arm near HOME), the highest palm-down frame before the first grasp (survey-like) and the last open-gripper frame
before it (hover-like), runs policy.perc_net.inventory and policy.topdown.inventory, and writes overlays + detections
to the volume (perc/real_check/<tag>/). CPU only. Not part of the policy.

    PYTHONPATH=. modal run infra/perc/real_check.py --weights perc/final/weights --tag cnt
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
    .pip_install("pandas", "pyarrow")
    .env({"PYTHONPATH": "/submission", "HF_HUB_OFFLINE": "0", "OMP_NUM_THREADS": "8"})
    .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
)
app = modal.App("perc-real-held", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")
REPO_ID, REV = "w3joe/reality-check-dataset", "v3.0"


@app.function(cpu=8, memory=32000, timeout=3600, volumes={"/artifacts": artifacts})
def check(weights: str, tag: str) -> dict:
    import json
    import os
    import sys

    import cv2
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/submission")
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}"
    import torch
    torch.set_num_threads(8)
    from policy import perc_net
    from policy.camera_geometry import camera_rig, project
    from policy.skills import TABLE_Z, palm_kinematics

    get = lambda f: hf_hub_download(REPO_ID, f, repo_type="dataset", revision=REV)
    eps = pd.read_parquet(get("meta/episodes/chunk-000/file-000.parquet"))
    data = pd.concat([pd.read_parquet(get(f"data/chunk-000/file-{i:03d}.parquet")) for i in range(2)])
    wanted = {}
    for _, ep in eps.iterrows():
        e = int(ep["episode_index"])
        task = ep["tasks"][0] if isinstance(ep["tasks"], (list, np.ndarray)) else str(ep["tasks"])
        rows = data[data["episode_index"] == e].sort_values("frame_index")
        state = np.stack(rows["observation.state"].to_numpy())
        grip = state[:, 6]
        z = np.array([palm_kinematics(q[:6])[0][2] - TABLE_Z for q in state])
        lo, hi = np.percentile(grip, 5), np.percentile(grip, 95)
        closed = np.abs(grip - grip[0]) > 0.5 * (hi - lo + 1e-6)
        idx = np.flatnonzero(closed & (z > 0.15))
        if len(idx) < 3:
            continue
        fi = int(ep["videos/observation.images.wrist/file_index"])
        t0 = float(ep["videos/observation.images.wrist/from_timestamp"])
        for k in idx[np.linspace(0, len(idx) - 1, 3).astype(int)]:
            wanted.setdefault(fi, []).append((int(round((t0 + k / 20.0) * 20)), e, int(k), state[k, :6].tolist(), task))
    out_dir = pathlib.Path("/artifacts/perc/real_check") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    have2 = (pathlib.Path(os.environ["RC_WEIGHTS_DIR"]) / "perc_held2").is_dir()
    for fi, items in sorted(wanted.items()):
        cap = cv2.VideoCapture(get(f"videos/observation.images.wrist/chunk-000/file-{fi:03d}.mp4"))
        need = {}
        for it in items:
            need.setdefault(it[0], []).append(it)
        idx, last = 0, max(need)
        while idx <= last:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in need:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for frame, e, k, q, task in need[idx]:
                    cam = camera_rig(np.asarray(q))[1]
                    img = bgr.copy()
                    tip, head, sc = perc_net.held_points(rgb, q)
                    rec = {"episode": e, "k": k, "task": task, "bolt_scores": sc, "span_mm": 1000 * float(np.linalg.norm(head - tip))}
                    for p, col in ((tip, (0, 255, 0)), (head, (255, 0, 0))):
                        xy, okp = project(p, cam)
                        if okp:
                            cv2.circle(img, (int(xy[0] * 640), int(xy[1] * 360)), 5, col, -1)
                    if have2:
                        pts = perc_net.held2_points(rgb, q)
                        rec["ring_score"] = pts["ring"][1]
                        xy, okp = project(pts["ring"][0], cam)
                        if okp and pts["ring"][1] > 0.3:
                            cv2.circle(img, (int(xy[0] * 640), int(xy[1] * 360)), 5, (0, 0, 255), -1)
                        for sp, ss in pts["seats"]:
                            xy, okp = project(sp, cam)
                            if okp:
                                cv2.drawMarker(img, (int(xy[0] * 640), int(xy[1] * 360)), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
                    cv2.putText(img, f"ep{e} k{k} {task[:30]} bolt {sc[0]:.2f}/{sc[1]:.2f} span {rec['span_mm']:.0f}mm "
                                f"ring {rec.get('ring_score', 0):.2f}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    cv2.imwrite(str(out_dir / f"ep{e:02d}_k{k:03d}.jpg"), img)
                    results.append(rec)
            idx += 1
        cap.release()
    (out_dir / "held.json").write_text(json.dumps(results, indent=1))
    artifacts.commit()
    return {"frames": len(results)}


@app.local_entrypoint()
def main(weights: str = "perc/final2/weights", tag: str = "held"):
    print(check.remote(weights, tag))
