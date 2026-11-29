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
app = modal.App("perc-real", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")
REPO_ID, REV = "w3joe/reality-check-dataset", "v3.0"


@app.function(cpu=8, memory=32000, timeout=3600, volumes={"/artifacts": artifacts})
def check(weights: str, tag: str, max_eps: int = 90) -> dict:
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
    from policy import perc_net, topdown
    from policy.camera_geometry import camera_rig, project
    from policy.skills import TABLE_Z, palm_kinematics

    get = lambda f: hf_hub_download(REPO_ID, f, repo_type="dataset", revision=REV)
    eps = pd.read_parquet(get("meta/episodes/chunk-000/file-000.parquet"))
    tasks = pd.read_parquet(get("meta/tasks.parquet"))
    data = pd.concat([pd.read_parquet(get(f"data/chunk-000/file-{i:03d}.parquet")) for i in range(2)])
    print("episode columns:", [c for c in eps.columns if "wrist" in c or c in ("episode_index", "tasks", "length")], flush=True)
    wanted = {}  # (file_index) -> list of (frame_in_file, episode, kind, joints)
    picks = []
    for _, ep in eps.head(max_eps).iterrows():
        e = int(ep["episode_index"])
        rows = data[data["episode_index"] == e].sort_values("frame_index")
        state = np.stack(rows["observation.state"].to_numpy())
        grip = state[:, 6]
        palms = [palm_kinematics(q[:6]) for q in state]
        z = np.array([p[0][2] - TABLE_Z for p in palms])
        down = np.array([-p[1][2, 2] for p in palms])  # palm z axis pointing down -> +1 (sign convention checked below)
        g0 = grip[0]
        closing = np.flatnonzero(np.abs(grip - g0) > 0.3 * (np.abs(grip).max() - np.abs(grip).min() + 1e-6))
        first_grasp = int(closing[0]) if len(closing) else len(grip) - 1
        k_start = 0
        pre = np.arange(0, max(first_grasp, 1))
        k_high = int(pre[np.argmax(z[pre] + 0.0 * down[pre])])
        k_hover = int(max(first_grasp - 10, 0))
        fi = int(ep["videos/observation.images.wrist/file_index"])
        t0 = float(ep["videos/observation.images.wrist/from_timestamp"])
        task = ep["tasks"][0] if isinstance(ep["tasks"], (list, np.ndarray)) else str(ep["tasks"])
        for kind, k in (("start", k_start), ("high", k_high), ("hover", k_hover)):
            frame = int(round((t0 + k / 20.0) * 20))
            wanted.setdefault(fi, []).append((frame, e, kind, state[k, :6].tolist(), float(z[k]), float(down[k]), task))
    out_dir = pathlib.Path("/artifacts/perc/real_check") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    perc_net.load()
    results = []
    for fi, items in sorted(wanted.items()):
        path = get(f"videos/observation.images.wrist/chunk-000/file-{fi:03d}.mp4")
        cap = cv2.VideoCapture(path)
        need = {it[0]: [] for it in items}
        for it in items:
            need[it[0]].append(it)
        idx, last = 0, max(need)
        while idx <= last:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in need:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for frame, e, kind, q, zz, dd, task in need[idx]:
                    cam = camera_rig(np.asarray(q))[1]
                    dets = perc_net.inventory(rgb, q, workspace=False)
                    base = topdown.inventory(rgb, q)
                    img = bgr.copy()
                    for d in dets:
                        xy, okp = project(np.asarray(d.position), cam)
                        if okp:
                            u, v = int(xy[0] * 640), int(xy[1] * 360)
                            cv2.circle(img, (u, v), 4, (0, 0, 255), -1)
                            cv2.putText(img, f"{d.sku.replace('bolt_', 'B').replace('nut_', 'N').replace('washer_', 'W')} {d.pose[:4]} {d.score:.2f}",
                                        (u + 5, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                    for d in base:
                        xy, okp = project(np.asarray(d.position), cam)
                        if okp:
                            cv2.drawMarker(img, (int(xy[0] * 640), int(xy[1] * 360)), (255, 200, 0), cv2.MARKER_CROSS, 10, 2)
                    cv2.putText(img, f"ep{e} {kind} {task[:28]} palm_z={zz:.2f} down={dd:+.2f}", (5, 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
                    name = f"ep{e:02d}_{kind}.jpg"
                    cv2.imwrite(str(out_dir / name), img)
                    cv2.imwrite(str(out_dir / f"raw_ep{e:02d}_{kind}.jpg"), bgr)
                    results.append({"episode": e, "kind": kind, "task": task, "palm_z": zz, "down": dd, "joints": q,
                                    "learned": [(d.sku, d.pose, round(d.score, 3), np.round(d.position, 4).tolist()) for d in dets],
                                    "classical": [(d.sku, d.pose, round(d.score, 3), np.round(d.position, 4).tolist()) for d in base]})
            idx += 1
        cap.release()
    (out_dir / "detections.json").write_text(json.dumps(results, indent=1))
    artifacts.commit()
    return {"frames": len(results), "tasks": tasks.index.tolist() if hasattr(tasks, "index") else None}


@app.local_entrypoint()
def main(weights: str = "perc/final/weights", tag: str = "cnt", max_eps: int = 90):
    print(check.remote(weights, tag, max_eps))
