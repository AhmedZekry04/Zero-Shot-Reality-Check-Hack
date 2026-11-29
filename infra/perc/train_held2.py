"""Train the in-hand model v2: wrist frame while carrying a part -> carried part keypoints + the target seat.

Keypoint channels (heatmap + per-channel sub-pixel offset + distance along the camera ray):
  0 bolt tip, 1 bolt head top, 2 nut/washer centre, 3 target seat point (hole/pocket top centre, or the top of the
  standing bolt a washer goes onto). Nut flat yaw (6*theta, camera-heading frame) is regressed at the ring centre.
Initialised from an earlier model (encoder + decoder). Not part of the policy.

    PYTHONPATH=. modal run --detach infra/perc/train_held2.py --data perc/data/held2/a,perc/data/held/a,perc/data/held/b \
        --init perc/final/weights/perc_held --out perc/models/held2_a
"""
from __future__ import annotations

import pathlib

import modal

from infra.perc.train import Frames, gpu_augment, image, load_shards, strong_augment  # noqa: F401

app = modal.App("perc-train-held2", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")
POINTS = ("tip", "head", "ring", "seat")
SIGMA = 2.0


def row_points(row):
    """Carried-part keypoints of a row, and every hole/pocket mouth ("seats", a list) when the row records them."""
    pts = {}
    if "tip" in row:
        pts["tip"], pts["head"] = row["tip"], row["head"]
    elif row.get("kind") in ("nut", "washer"):
        pts["ring"] = row["centre"]
    if row.get("seats"):
        pts["seat"] = [s["point"] for s in row["seats"]]
    return pts


def held2_targets(row):
    import math

    import numpy as np
    from policy.camera_geometry import project
    from policy.perc_net import HEIGHT_UNIT, IMG_H, IMG_W, PAD_H, STRIDE, heading

    H, W = PAD_H // STRIDE, IMG_W // STRIDE
    n = len(POINTS)
    hm = np.zeros((n, H, W), np.float32)
    mask = np.zeros((n, H, W), np.float32)
    off = np.zeros((2 * n, H, W), np.float32)
    depth = np.zeros((n, H, W), np.float32)
    yaw = np.zeros((2, H, W), np.float32)
    yaw_mask = np.zeros((H, W), np.float32)
    cam = np.asarray(row["cam_rig"], float)
    psi = heading(cam)
    gy, gx = np.mgrid[0:H, 0:W]
    weight = np.ones(n, np.float32)
    pts_all = row_points(row)
    if "seat" not in pts_all:
        weight[POINTS.index("seat")] = 0.0  # older rows: seat positions unknown, do not supervise that channel
    for k, key in enumerate(POINTS):
        plist = pts_all.get(key)
        if plist is None:
            continue
        plist = plist if key == "seat" else [plist]
        for p in plist:
            p = np.asarray(p, float)
            xy, ok = project(p, cam)
            cx, cy = xy[0] * IMG_W / STRIDE, xy[1] * IMG_H / STRIDE
            if not ok or not (0 <= cx < W and 0 <= cy < IMG_H / STRIDE):
                continue
            hm[k] = np.maximum(hm[k], np.exp(-((gx + 0.5 - cx) ** 2 + (gy + 0.5 - cy) ** 2) / (2 * SIGMA ** 2)))
            ix, iy = int(cx), int(cy)
            hm[k, iy, ix] = 1.0
            d = float(np.linalg.norm(p - cam[:3])) / HEIGHT_UNIT
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < W and 0 <= jy < H and not (mask[k, jy, jx] and (dx or dy)):
                        mask[k, jy, jx] = 1.0 if not (dx or dy) else 0.5
                        off[2 * k:2 * k + 2, jy, jx] = (cx - jx, cy - jy)
                        depth[k, jy, jx] = d
                        if key == "ring" and row.get("kind") == "nut" and "yaw" in row:
                            t = 6 * (row["yaw"] - psi)
                            yaw[:, jy, jx] = (math.cos(t), math.sin(t))
                            yaw_mask[jy, jx] = 1.0
    return {"hm": hm, "mask": mask, "off": off, "depth": depth, "yaw": yaw, "yaw_mask": yaw_mask, "hm_w": weight}


class Held2Frames(Frames):
    def __getitem__(self, i):
        import cv2
        import numpy as np
        import torch

        cv2.setNumThreads(1)
        bgr = cv2.imdecode(self.img[self.img_offs[i]:self.img_offs[i + 1]], cv2.IMREAD_COLOR)
        if self.augment and np.random.random() < 0.3:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(np.random.randint(60, 95))])
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        row = self.row(i)
        t = held2_targets(row)
        return (torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), torch.tensor(row["cam_rig"], dtype=torch.float64),
                {k: torch.from_numpy(v) for k, v in t.items()})


def held2_losses(out, t):
    import torch
    pred = torch.sigmoid(out["hm"].float()).clamp(1e-4, 1 - 1e-4)
    gt = t["hm"]
    pos = (gt > 0.999).float()
    w = t["hm_w"][:, :, None, None]
    l_hm = (-(torch.log(pred) * (1 - pred) ** 2 * pos * w).sum()
            - (torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * (1 - pos) * w).sum()) / (pos * w).sum().clamp(min=1)
    m = t["mask"]
    msum = m.sum().clamp(min=1)
    b, n = m.shape[:2]
    o = out["off"].float().view(b, n, 2, *m.shape[-2:])
    go = t["off"].view(b, n, 2, *m.shape[-2:])
    l_off = ((o - go).abs().sum(2) * m).sum() / msum
    l_d = ((out["height"].float() - t["depth"]).abs() * m).sum() / msum
    ym = t["yaw_mask"]
    l_yaw = ((out["yaw"].float() - t["yaw"]).abs().sum(1) * ym).sum() / ym.sum().clamp(min=1)
    return l_hm + l_off + l_d + 0.5 * l_yaw, {"hm": l_hm.item(), "off": l_off.item(), "depth_cm": l_d.item(),
                                             "yaw": l_yaw.item()}


def decode_all(out, b, cam, k, thr=0.3):
    """Every peak of channel k (3x3 NMS, score >= thr) -> [(3D point, score)]."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from policy.perc_net import HEIGHT_UNIT, STRIDE, pixel_ray
    hm = torch.sigmoid(out["hm"][b, k])
    peaks = (hm == F.max_pool2d(hm[None, None], 3, 1, 1)[0, 0]) & (hm >= thr)
    res = []
    for iy, ix in torch.nonzero(peaks).tolist()[:12]:
        px = ((ix + float(out["off"][b, 2 * k, iy, ix])) * STRIDE, (iy + float(out["off"][b, 2 * k + 1, iy, ix])) * STRIDE)
        d = float(out["height"][b, k, iy, ix]) * HEIGHT_UNIT
        res.append((np.asarray(cam[:3]) + d * pixel_ray(px, cam), float(hm[iy, ix])))
    return res


def decode(out, b, cam, k):
    """Keypoint k of batch item b -> (3D point, score)."""
    import numpy as np
    import torch
    from policy.perc_net import HEIGHT_UNIT, STRIDE, pixel_ray
    hm = torch.sigmoid(out["hm"][b, k])
    flat = int(torch.argmax(hm))
    iy, ix = divmod(flat, hm.shape[-1])
    px = ((ix + float(out["off"][b, 2 * k, iy, ix])) * STRIDE, (iy + float(out["off"][b, 2 * k + 1, iy, ix])) * STRIDE)
    d = float(out["height"][b, k, iy, ix]) * HEIGHT_UNIT
    return np.asarray(cam[:3]) + d * pixel_ray(px, cam), float(hm[iy, ix]), (iy, ix)


@app.function(gpu=["H100", "A100-80GB", "L40S", "A100-40GB"], cpu=16, memory=131072, timeout=3 * 3600,
              volumes={"/artifacts": artifacts})
def train_held2(data: str, init: str, out: str, epochs: int = 12, batch: int = 32, lr: float = 4e-4,
                strong: bool = True, seat_table: str = "") -> dict:
    import json
    import math
    import sys
    import time

    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, "/submission")
    from policy.camera_geometry import camera_rig
    from policy.perc_net import batch_input, build_model, heading

    frames, rows = [], []
    for d in data.split(","):
        f, r = load_shards(f"/artifacts/{d}")
        for row in r:
            row.setdefault("kind", "bolt" if "tip" in row else row.get("kind"))
        frames += f
        rows += r
    table = json.loads((pathlib.Path("/artifacts") / seat_table).read_text()) if seat_table else {}
    added = 0
    for r in rows:
        r["cam_rig"] = camera_rig(np.asarray(r["joints"], float))[1].tolist()
        if "seats" not in r and f"{r['task']}|{r['seed']}" in table:
            r["seats"] = table[f"{r['task']}|{r['seed']}"]["seats"]
            added += 1
    print(f"seat labels added from the table to {added} rows", flush=True)
    episodes = sorted({(r["task"], r["seed"]) for r in rows})
    rng = np.random.default_rng(0)
    val_eps = {e for e in episodes if rng.random() < 0.1} or {episodes[-1]}
    tr = [i for i, r in enumerate(rows) if (r["task"], r["seed"]) not in val_eps]
    va = [i for i, r in enumerate(rows) if (r["task"], r["seed"]) in val_eps]
    print(f"{len(rows)} frames, {len(episodes)} episodes; train {len(tr)} val {len(va)} on "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    train_ds = Held2Frames([frames[i] for i in tr], [rows[i] for i in tr], True)
    val_ds = Held2Frames([frames[i] for i in va], [rows[i] for i in va], False)
    val_rows = [rows[i] for i in va]
    del frames, rows
    loader = torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=12, drop_last=True,
                                         persistent_workers=True, pin_memory=True)
    vloader = torch.utils.data.DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=6)
    init_dir = pathlib.Path("/artifacts") / init
    backbone = json.loads((init_dir / "perc.json").read_text()).get("backbone", "resnet34")
    net = build_model(backbone, pretrained=False, n_classes=len(POINTS), n_points=len(POINTS))
    state = {k: v for k, v in load_file(str(init_dir / "perc.safetensors")).items()
             if not k.startswith(("hm.", "off.", "height.")) or not k.endswith(("2.weight", "2.bias"))}
    print("init", init, "missing", len(net.load_state_dict(state, strict=False).missing_keys), flush=True)
    net = net.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    dest = pathlib.Path("/artifacts") / out / "weights" / "perc_held2"  # seat channel = every hole/pocket mouth
    dest.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(epochs):
        net.train()
        te = time.time()
        for rgb, cams, t in loader:
            rgb = (strong_augment if strong else gpu_augment)(rgb.cuda(non_blocking=True).float())
            x = batch_input(rgb, cams).to(memory_format=torch.channels_last)
            t = {k: v.cuda(non_blocking=True) for k, v in t.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            loss, parts = held2_losses(o, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        net.eval()
        errs = {k: [] for k in ("tip", "head", "ring", "seat", "ring_rel_seat_xy", "tip_rel_seat_xy", "nut_yaw_deg")}
        with torch.no_grad():
            k0 = 0
            for rgb, cams, t in vloader:
                x = batch_input(rgb.cuda(), cams).to(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net(x)
                o = {k: v.float() for k, v in o.items()}
                for b in range(x.shape[0]):
                    row = val_rows[k0 + b]
                    cam = np.asarray(row["cam_rig"], float)
                    gt = row_points(row)
                    est = {}
                    for k, key in enumerate(POINTS):
                        if key in gt and key != "seat":
                            p, sc, cell = decode(o, b, cam, k)
                            est[key] = (p, cell)
                            errs[key].append(1000 * float(np.linalg.norm(p - np.asarray(gt[key]))))
                    if "seat" in gt and row.get("seat"):
                        s_gt = np.asarray(row["seat"]["point"])
                        cands = decode_all(o, b, cam, POINTS.index("seat"))
                        if cands:
                            s_est = min(cands, key=lambda c: np.linalg.norm(c[0][:2] - s_gt[:2]))[0]
                            errs["seat"].append(1000 * float(np.linalg.norm(s_est - s_gt)))
                            est["seat"] = (s_est, None)
                    if "seat" in est:
                        s_est = est["seat"][0]
                        for key, name in (("ring", "ring_rel_seat_xy"), ("tip", "tip_rel_seat_xy")):
                            if key in est:
                                rel_e = est[key][0][:2] - s_est[:2]
                                rel_g = np.asarray(gt[key])[:2] - s_gt[:2]
                                errs[name].append(1000 * float(np.linalg.norm(rel_e - rel_g)))
                    if "ring" in est and row.get("kind") == "nut" and "yaw" in row:
                        iy, ix = est["ring"][1]
                        th = math.atan2(float(o["yaw"][b, 1, iy, ix]), float(o["yaw"][b, 0, iy, ix])) / 6 + heading(cam)
                        e = (th - row["yaw"] + math.pi / 6) % (math.pi / 3) - math.pi / 6
                        errs["nut_yaw_deg"].append(abs(math.degrees(e)))
                k0 += x.shape[0]
        summary = {k: (round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2), len(v))
                   for k, v in errs.items() if v}
        history.append({"epoch": epoch, "val_median_p90_n": summary, "secs": round(time.time() - te)})
        print(f"epoch {epoch} {time.time() - te:.0f}s val (median, p90, n) {summary}", flush=True)
        save_file({k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()},
                  str(dest / "perc.safetensors"))
        (dest / "perc.json").write_text(json.dumps({"backbone": backbone, "points": list(POINTS), "n_points": len(POINTS),
                                                    "depth_unit_m": 0.01, "history": history}, indent=1))
        artifacts.commit()
    return {"out": out, "history": history[-2:]}


@app.local_entrypoint()
def main(data: str = "perc/data/held2/a,perc/data/held/a,perc/data/held/b",
         init: str = "perc/final/weights/perc_held", out: str = "perc/models/held2_a", epochs: int = 12,
         strong: bool = True, seat_table: str = ""):
    print(train_held2.remote(data, init, out, epochs, 32, 4e-4, strong, seat_table))
