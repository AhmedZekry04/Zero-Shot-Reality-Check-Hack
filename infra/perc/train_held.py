"""Train the held-bolt keypoint model: wrist frame while carrying a bolt -> tip and head-top 3D points.

Same network as the inventory (policy/perc_net.py) with 2 heatmap channels (tip, head top); the "height" head
regresses each point's distance from the camera along its pixel ray (cm). Initialised from an inventory model.

    modal run --detach infra/perc/train_held.py --data perc/data/held/a --init perc/models/r34_quick/weights/perc \
        --out perc/models/held_a

Not part of the policy.
"""
from __future__ import annotations

import pathlib

import modal

from infra.perc.train import Frames, gpu_augment, image, load_shards  # noqa: F401  (same image / helpers)

app = modal.App("perc-train-held", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")
SIGMA = 2.0


def held_targets(row):
    import numpy as np
    from policy.camera_geometry import project
    from policy.perc_net import HEIGHT_UNIT, IMG_H, IMG_W, PAD_H, STRIDE

    H, W = PAD_H // STRIDE, IMG_W // STRIDE
    hm = np.zeros((2, H, W), np.float32)
    reg_mask = np.zeros((H, W), np.float32)
    off = np.zeros((2, H, W), np.float32)
    depth = np.zeros((1, H, W), np.float32)
    cam = np.asarray(row["cam_rig"], float)
    gy, gx = np.mgrid[0:H, 0:W]
    for k, key in enumerate(("tip", "head")):
        p = np.asarray(row[key], float)
        xy, ok = project(p, cam)
        cx, cy = xy[0] * IMG_W / STRIDE, xy[1] * IMG_H / STRIDE
        if not ok or not (0 <= cx < W and 0 <= cy < IMG_H / STRIDE):
            continue
        g = np.exp(-((gx + 0.5 - cx) ** 2 + (gy + 0.5 - cy) ** 2) / (2 * SIGMA ** 2))
        hm[k] = np.maximum(hm[k], g)
        ix, iy = int(cx), int(cy)
        hm[k, iy, ix] = 1.0
        d = float(np.linalg.norm(p - cam[:3])) / HEIGHT_UNIT
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < W and 0 <= jy < H and not (reg_mask[jy, jx] and (dx or dy)):
                    reg_mask[jy, jx] = 1.0 if not (dx or dy) else 0.5
                    off[:, jy, jx] = (cx - jx, cy - jy)
                    depth[0, jy, jx] = d
    return {"hm": hm, "ignore": np.zeros((H, W), np.float32), "reg_mask": reg_mask, "off": off, "height": depth}


class HeldFrames(Frames):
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
        t = held_targets(row)
        return (torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), torch.tensor(row["cam_rig"], dtype=torch.float64),
                {k: torch.from_numpy(v) for k, v in t.items()})


def held_losses(out, t):
    import torch
    pred = torch.sigmoid(out["hm"].float()).clamp(1e-4, 1 - 1e-4)
    gt = t["hm"]
    pos = (gt > 0.999).float()
    neg_w = (1 - gt) ** 4
    l_hm = (-(torch.log(pred) * (1 - pred) ** 2 * pos).sum()
            - (torch.log(1 - pred) * pred ** 2 * neg_w * (1 - pos)).sum()) / pos.sum().clamp(min=1)
    m = t["reg_mask"]
    msum = m.sum().clamp(min=1)
    l_off = ((out["off"].float() - t["off"]).abs().sum(1) * m).sum() / msum
    l_d = ((out["height"].float() - t["height"]).abs()[:, 0] * m).sum() / msum
    return l_hm + l_off + l_d, {"hm": l_hm.item(), "off": l_off.item(), "depth_cm": l_d.item()}


@app.function(gpu=["H100", "A100-80GB", "L40S", "A100-40GB", "A10G"], cpu=16, memory=131072, timeout=3 * 3600,
              volumes={"/artifacts": artifacts})
def train_held(data: str, init: str, out: str, epochs: int = 10, batch: int = 32, lr: float = 4e-4) -> dict:
    import json
    import math
    import sys
    import time

    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, "/submission")
    from policy.camera_geometry import camera_rig
    from policy.perc_net import batch_input, build_model

    frames, rows = [], []
    for d in data.split(","):
        f, r = load_shards(f"/artifacts/{d}")
        frames += f
        rows += r
    for r in rows:
        r["cam_rig"] = camera_rig(np.asarray(r["joints"], float))[1].tolist()
    episodes = sorted({(r["task"], r["seed"]) for r in rows})
    rng = np.random.default_rng(0)
    val_eps = {e for e in episodes if rng.random() < 0.1} or {episodes[-1]}
    tr = [i for i, r in enumerate(rows) if (r["task"], r["seed"]) not in val_eps]
    va = [i for i, r in enumerate(rows) if (r["task"], r["seed"]) in val_eps]
    print(f"{len(rows)} frames from {len(episodes)} episodes; train {len(tr)} val {len(va)} on "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    train_ds = HeldFrames([frames[i] for i in tr], [rows[i] for i in tr], True)
    val_ds = HeldFrames([frames[i] for i in va], [rows[i] for i in va], False)
    val_rows = [rows[i] for i in va]
    del frames, rows
    loader = torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=12, drop_last=True,
                                         persistent_workers=True, pin_memory=True)
    vloader = torch.utils.data.DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=6)
    init_dir = pathlib.Path("/artifacts") / init
    card0 = json.loads((init_dir / "perc.json").read_text())
    backbone = card0.get("backbone", "resnet34")
    net = build_model(backbone, pretrained=False, n_classes=2)
    state = {k: v for k, v in load_file(str(init_dir / "perc.safetensors")).items() if not k.startswith("hm.")}
    missing = net.load_state_dict(state, strict=False)
    print("init from", init, "missing", len(missing.missing_keys), flush=True)
    net = net.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    dest = pathlib.Path("/artifacts") / out / "weights" / "perc_held"
    dest.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(epochs):
        net.train()
        te = time.time()
        for rgb, cams, t in loader:
            rgb = gpu_augment(rgb.cuda(non_blocking=True).float())
            x = batch_input(rgb, cams).to(memory_format=torch.channels_last)
            t = {k: v.cuda(non_blocking=True) for k, v in t.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            loss, parts = held_losses(o, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        # validation: 3D error of decoded tip/head (argmax peak + offset + depth along the ray)
        net.eval()
        errs = {"tip": [], "head": []}
        vl = []
        with torch.no_grad():
            k0 = 0
            for rgb, cams, t in vloader:
                x = batch_input(rgb.cuda(), cams).to(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net(x)
                o = {k: v.float() for k, v in o.items()}
                _, parts = held_losses(o, {k: v.cuda() for k, v in t.items()})
                vl.append(parts)
                hm = torch.sigmoid(o["hm"])
                for b in range(x.shape[0]):
                    row = val_rows[k0 + b]
                    cam = np.asarray(row["cam_rig"], float)
                    for c, key in enumerate(("tip", "head")):
                        flat = int(torch.argmax(hm[b, c]))
                        iy, ix = divmod(flat, hm.shape[-1])
                        px = ((ix + float(o["off"][b, 0, iy, ix])) * 4, (iy + float(o["off"][b, 1, iy, ix])) * 4)
                        d = float(o["height"][b, 0, iy, ix]) * 0.01
                        from policy.perc_net import pixel_ray
                        p = cam[:3] + d * pixel_ray(px, cam)
                        errs[key].append(float(np.linalg.norm(p - np.asarray(row[key]))) * 1000)
                k0 += x.shape[0]
        summary = {k: (round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2)) for k, v in errs.items()}
        history.append({"epoch": epoch, "err_mm_median_p90": summary, "secs": round(time.time() - te)})
        print(f"epoch {epoch} {time.time() - te:.0f}s val 3D error mm (median, p90) {summary} "
              f"loss {np.mean([p['hm'] for p in vl]):.3f}/{np.mean([p['depth_cm'] for p in vl]):.3f}", flush=True)
        save_file({k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()},
                  str(dest / "perc.safetensors"))
        (dest / "perc.json").write_text(json.dumps({"backbone": backbone, "n_classes": 2, "points": ["tip", "head"],
                                                    "depth_unit_m": 0.01, "history": history}, indent=1))
        artifacts.commit()
    return {"out": out, "history": history[-2:]}


@app.local_entrypoint()
def main(data: str = "perc/data/held/a", init: str = "perc/models/r34_quick/weights/perc",
         out: str = "perc/models/held_a", epochs: int = 10):
    print(train_held.remote(data, init, out, epochs))
