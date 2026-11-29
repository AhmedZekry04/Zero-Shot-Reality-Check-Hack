"""Train the learned wrist inventory (policy/perc_net.py) on the rendered shards, on an H100.

    modal run --detach infra/perc/train.py --data perc/data/v1 --out perc/models/r34_a --backbone resnet34 --epochs 24

Writes <out>/weights/perc/{perc.safetensors, perc.json} in volume zeroshot-eval-artifacts (the policy reads
$RC_WEIGHTS_DIR/perc). Not part of the policy.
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
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "OMP_NUM_THREADS": "1", "PYTHONPATH": "/submission",
          "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
          "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"})
    .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "infra" / "perc", "/submission/infra/perc", ignore=["**/__pycache__", "pack"])
)
app = modal.App("perc-train", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


def load_shards(root, limit=None):
    import json
    import numpy as np
    frames, rows = [], []
    root = pathlib.Path(root)
    files = [root] if root.suffix == ".npz" else sorted(root.glob("shard_*.npz"))[:limit]
    for f in files:
        z = np.load(f)
        offs = np.r_[0, np.cumsum(z["lengths"])]
        blob = z["jpeg"]
        rs = json.loads(bytes(z["labels"]).decode())
        for i, r in enumerate(rs):
            frames.append(blob[offs[i]:offs[i + 1]].copy())
            rows.append(r)
    return frames, rows


POSE_INDEX = {("bolt", "lying"): 0, ("bolt", "standing"): 1, ("bolt", "leaning"): 2,
              ("nut", "flat"): 0, ("nut", "edge"): 3, ("washer", "flat"): 0, ("washer", "edge"): 3}
POS_PX, IGNORE_PX = 40, 8


def make_targets(row):
    """Stride-4 targets for one frame."""
    import math
    import numpy as np
    from policy.perc_net import HEIGHT_UNIT, IMG_H, IMG_W, PAD_H, SKUS, STRIDE, TABLE_Z, heading
    from policy.camera_geometry import project

    H, W = PAD_H // STRIDE, IMG_W // STRIDE
    hm = np.zeros((len(SKUS), H, W), np.float32)
    ignore = np.zeros((H, W), np.float32)  # 1 = do not penalise negatives here
    reg_mask = np.zeros((H, W), np.float32)
    off = np.zeros((2, H, W), np.float32)
    height = np.zeros((1, H, W), np.float32)
    axis = np.zeros((3, H, W), np.float32)
    signed = np.zeros((1, H, W), np.float32)
    yaw = np.zeros((2, H, W), np.float32)
    yaw_mask = np.zeros((H, W), np.float32)
    pose = np.full((H, W), -1, np.int64)
    cam = np.asarray(row["cam_rig"], float)
    psi = heading(cam)
    c, s = math.cos(-psi), math.sin(-psi)
    unturn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    gy, gx = np.mgrid[0:H, 0:W]
    for p, v in zip(row["parts"], row["vis"]):
        if p["sku"] not in SKUS:
            continue
        xy, ok = project(np.asarray(p["centre"], float), cam)
        px = v["px"]
        cx, cy = xy[0] * IMG_W / STRIDE, xy[1] * IMG_H / STRIDE
        inside = bool(ok) and 0 <= cx < W and 0 <= cy < IMG_H / STRIDE
        if px < IGNORE_PX:
            continue
        if px < POS_PX or not inside:
            if v["bbox"] is not None:
                x0, y0, x1, y1 = (np.array(v["bbox"]) / STRIDE).astype(int)
                ignore[max(0, y0 - 1):y1 + 2, max(0, x0 - 1):x1 + 2] = 1
            continue
        sigma = float(np.clip(math.sqrt(px) / STRIDE / 5.0, 0.8, 3.0))
        g = np.exp(-((gx + 0.5 - cx) ** 2 + (gy + 0.5 - cy) ** 2) / (2 * sigma ** 2))
        k = SKUS.index(p["sku"])
        hm[k] = np.maximum(hm[k], g)
        ix, iy = int(cx), int(cy)
        hm[k, iy, ix] = 1.0
        a = unturn @ np.asarray(p["axis"], float)
        kp = POSE_INDEX.get((p["kind"], p["pose"]), -1)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                jx, jy = ix + dx, iy + dy
                if not (0 <= jx < W and 0 <= jy < H):
                    continue
                if reg_mask[jy, jx] and (dx or dy):
                    continue
                reg_mask[jy, jx] = 1.0 if (dx == 0 and dy == 0) else 0.5
                off[:, jy, jx] = (cx - jx, cy - jy)
                height[0, jy, jx] = (p["centre"][2] - TABLE_Z) / HEIGHT_UNIT
                axis[:, jy, jx] = a
                signed[0, jy, jx] = 1.0 if p["kind"] == "bolt" else 0.0
                pose[jy, jx] = kp
                if p["kind"] == "nut" and p["pose"] == "flat" and "yaw" in p:
                    t = 6 * (p["yaw"] - psi)
                    yaw[:, jy, jx] = (math.cos(t), math.sin(t))
                    yaw_mask[jy, jx] = 1.0
    return {"hm": hm, "ignore": ignore, "reg_mask": reg_mask, "off": off, "height": height, "axis": axis,
            "signed": signed, "yaw": yaw, "yaw_mask": yaw_mask, "pose": pose}


def pack(items):
    """List of byte arrays -> (one contiguous uint8 buffer, offsets): no per-item Python objects, so forked
    DataLoader workers share the pages instead of copying them on every refcount touch."""
    import numpy as np
    lengths = np.array([len(x) for x in items], np.int64)
    offs = np.r_[0, np.cumsum(lengths)]
    buf = np.empty(int(offs[-1]), np.uint8)
    for x, o in zip(items, offs[:-1]):
        buf[o:o + len(x)] = np.frombuffer(x, np.uint8) if isinstance(x, (bytes, bytearray)) else x
    return buf, offs


class Frames:
    def __init__(self, frames, rows, augment):
        import json
        self.img, self.img_offs = pack(frames)
        self.lab, self.lab_offs = pack([json.dumps(r).encode() for r in rows])
        self.n = len(rows)
        self.augment = augment

    def __len__(self):
        return self.n

    def row(self, i):
        import json
        return json.loads(bytes(self.lab[self.lab_offs[i]:self.lab_offs[i + 1]]))

    def __getitem__(self, i):
        import cv2
        import numpy as np
        import torch

        cv2.setNumThreads(1)
        bgr = cv2.imdecode(self.img[self.img_offs[i]:self.img_offs[i + 1]], cv2.IMREAD_COLOR)
        if self.augment and np.random.random() < 0.3:  # re-encode at a lower quality
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(np.random.randint(60, 95))])
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        row = self.row(i)
        t = make_targets(row)
        return (torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), torch.tensor(row["cam_rig"], dtype=torch.float64),
                {k: torch.from_numpy(v) for k, v in t.items()})


def gpu_augment(rgb):
    """Photometric augmentation on the GPU: rgb float (B, 3, H, W) 0..255."""
    import torch
    b, dev = rgb.shape[0], rgb.device
    x = rgb * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.75, 1.25) + torch.empty(b, 1, 1, 1, device=dev).uniform_(-20, 20)
    x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
    mean = x.mean(1, keepdim=True)
    x = mean + (x - mean) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    blur = torch.rand(b, device=dev) < 0.3
    if blur.any():
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k = (k[:, None] * k[None, :]) / 16.0
        xb = torch.nn.functional.conv2d(x[blur].reshape(-1, 1, *x.shape[-2:]), k[None, None], padding=1)
        x[blur] = xb.reshape(-1, 3, *x.shape[-2:])
    x = x + torch.randn_like(x) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0, 4)
    return x.clamp(0, 255)


def strong_augment(rgb):
    """Real-cell appearance randomisation on top of gpu_augment: gamma, specular glare blobs (the real table is
    glossy), colour casts, vignetting, heavier blur and sensor noise. rgb float (B, 3, H, W) 0..255."""
    import math

    import torch
    b, _, h, w = rgb.shape
    dev = rgb.device
    x = gpu_augment(rgb) / 255.0
    x = x.clamp(1e-4, 1) ** torch.empty(b, 1, 1, 1, device=dev).uniform_(0.7, 1.4)       # gamma
    yy = torch.linspace(-1, 1, h, device=dev).view(1, 1, h, 1)
    xx = torch.linspace(-1, 1, w, device=dev).view(1, 1, 1, w)
    for _ in range(3):                                                                    # glare blobs
        on = (torch.rand(b, 1, 1, 1, device=dev) < 0.5).float()
        cx, cy = torch.empty(b, 1, 1, 1, device=dev).uniform_(-1, 1), torch.empty(b, 1, 1, 1, device=dev).uniform_(-1, 1)
        sx = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.05, 0.4)
        sy = sx * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.4, 2.5)
        amp = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.2, 0.9)
        x = x + on * amp * torch.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    x = x * (1 - torch.empty(b, 1, 1, 1, device=dev).uniform_(0, 0.35) * (xx ** 2 + yy ** 2) / 2)  # vignetting
    x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.85, 1.15)                       # colour cast
    blur = torch.rand(b, device=dev) < 0.3
    if blur.any():
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev)
        k = (k[:, None] * k[None, :]) / 256.0
        xb = torch.nn.functional.conv2d(x[blur].reshape(-1, 1, h, w), k[None, None], padding=2)
        x[blur] = xb.reshape(-1, 3, h, w)
    x = x + torch.randn_like(x) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0, 0.03)
    return (x.clamp(0, 1) * 255.0)


def losses(out, t):
    import torch
    import torch.nn.functional as F

    pred = torch.sigmoid(out["hm"].float()).clamp(1e-4, 1 - 1e-4)
    gt = t["hm"]
    pos = (gt > 0.999).float()
    neg_w = (1 - gt) ** 4 * (1 - t["ignore"][:, None])
    pos_loss = -(torch.log(pred) * (1 - pred) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - pred) * pred ** 2 * neg_w * (1 - pos)).sum()
    npos = pos.sum().clamp(min=1)
    l_hm = (pos_loss + neg_loss) / npos
    m = t["reg_mask"]
    msum = m.sum().clamp(min=1)
    l_off = ((out["off"].float() - t["off"]).abs().sum(1) * m).sum() / msum
    l_h = ((out["height"].float() - t["height"]).abs()[:, 0] * m).sum() / msum
    a = F.normalize(out["axis"].float(), dim=1)
    ga = t["axis"]
    d_pos = (a - ga).abs().sum(1)
    d_neg = (a + ga).abs().sum(1)
    signed = t["signed"][:, 0]
    l_axis = ((signed * d_pos + (1 - signed) * torch.minimum(d_pos, d_neg)) * m).sum() / msum
    ym = t["yaw_mask"]
    l_yaw = ((out["yaw"].float() - t["yaw"]).abs().sum(1) * ym).sum() / ym.sum().clamp(min=1)
    l_pose = F.cross_entropy(out["pose"].float(), t["pose"], ignore_index=-1, reduction="none")
    pm = (t["pose"] >= 0).float() * m
    l_pose = (l_pose * pm).sum() / pm.sum().clamp(min=1)
    total = l_hm + l_off + 0.5 * l_h + l_axis + 0.5 * l_yaw + 0.5 * l_pose
    return total, {"hm": l_hm.item(), "off": l_off.item(), "h": l_h.item(), "axis": l_axis.item(),
                   "yaw": l_yaw.item(), "pose": l_pose.item()}


@app.function(gpu=["H100", "H200", "B200", "A100-80GB", "L40S", "A100-40GB"], cpu=24, memory=96000, timeout=4 * 3600,
              volumes={"/artifacts": artifacts})
def train(data: str, out: str, backbone: str = "resnet34", epochs: int = 24, batch: int = 32, lr: float = 6e-4,
          limit: int = 0, val_frac: float = 0.03, init: str = "", strong: bool = False) -> dict:
    import json
    import math
    import sys
    import time

    import numpy as np
    import torch
    from safetensors.torch import save_file

    sys.path.insert(0, "/submission")
    from policy.perc_net import SKUS, batch_input, build_model

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    frames, rows = [], []
    for d in data.split(","):
        f, r = load_shards(f"/artifacts/{d}", limit or None)
        frames += f
        rows += r
    n = len(rows)
    print(f"loaded {n} frames in {time.time() - t0:.0f}s on {torch.cuda.get_device_name(0)}", flush=True)
    # split by scene (task, seed) so validation scenes are unseen
    scenes = sorted({(r["task"], r["seed"]) for r in rows})
    rng = np.random.default_rng(0)
    val_scenes = set(map(tuple, np.array(scenes, dtype=object)[rng.random(len(scenes)) < val_frac].tolist()))
    tr = [i for i, r in enumerate(rows) if (r["task"], r["seed"]) not in val_scenes]
    va = [i for i, r in enumerate(rows) if (r["task"], r["seed"]) in val_scenes]
    train_ds = Frames([frames[i] for i in tr], [rows[i] for i in tr], True)
    val_ds = Frames([frames[i] for i in va], [rows[i] for i in va], False)
    del frames, rows
    import gc
    gc.collect()
    loader = torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=22, drop_last=True,
                                         persistent_workers=True, prefetch_factor=4, pin_memory=True)
    vloader = torch.utils.data.DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=8)
    from policy.perc_net import preprocess
    rgb0, cam0, _ = val_ds[0]
    ref = preprocess(rgb0.permute(1, 2, 0).numpy(), cam0.numpy())
    got = batch_input(rgb0[None].cuda(), cam0[None])[0].cpu().numpy()
    print("preprocess parity max|diff|", float(np.abs(ref - got).max()), flush=True)
    net = build_model(backbone, pretrained=not init)
    if init:  # fine-tune from an earlier inventory model
        from safetensors.torch import load_file
        net.load_state_dict(load_file(f"/artifacts/{init}/perc.safetensors"))
        print("init from", init, flush=True)
    net = net.cuda().to(memory_format=torch.channels_last)
    enc_params = list(net.enc.parameters())
    enc_ids = {id(p) for p in enc_params}
    other = [p for p in net.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr * 0.5}, {"params": other, "lr": lr}], weight_decay=1e-4)
    steps = epochs * len(loader)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    dest = pathlib.Path("/artifacts") / out / "weights" / "perc"
    dest.mkdir(parents=True, exist_ok=True)
    card = {"backbone": backbone, "skus": list(SKUS), "frames": len(tr), "data": data, "epochs": epochs}
    step = 0
    history = []
    best = None
    for epoch in range(epochs):
        net.train()
        te = time.time()
        agg = {}
        for rgb, cams, t in loader:
            rgb = (strong_augment if strong else gpu_augment)(rgb.cuda(non_blocking=True).float())
            x = batch_input(rgb, cams).to(memory_format=torch.channels_last)
            t = {k: v.cuda(non_blocking=True) for k, v in t.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_ = net(x)
            loss, parts = losses(out_, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            if step % 100 == 0:
                print(f"ep {epoch} step {step}/{steps} {time.time() - te:.0f}s loss {loss.item():.3f} " +
                      " ".join(f"{k}={v:.3f}" for k, v in parts.items()), flush=True)
        net.eval()
        vagg, nb = {}, 0
        with torch.no_grad():
            for rgb, cams, t in vloader:
                x = batch_input(rgb.cuda(), cams).to(memory_format=torch.channels_last)
                t = {k: v.cuda() for k, v in t.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_ = net(x)
                _, parts = losses(out_, t)
                for k, v in parts.items():
                    vagg[k] = vagg.get(k, 0.0) + v
                nb += 1
        vagg = {k: round(v / max(nb, 1), 4) for k, v in vagg.items()}
        vtot = vagg["hm"] + vagg["off"] + 0.5 * vagg["h"] + vagg["axis"] + 0.5 * vagg["yaw"] + 0.5 * vagg["pose"]
        history.append({"epoch": epoch, "val": vagg, "val_total": round(vtot, 4), "secs": round(time.time() - te)})
        print(f"epoch {epoch} done in {time.time() - te:.0f}s val {vagg} total {vtot:.4f}", flush=True)
        state = {k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()}
        save_file(state, str(dest / "perc.safetensors"))
        (dest / "perc.json").write_text(json.dumps({**card, "history": history}, indent=1))
        artifacts.commit()
    return {"out": out, "history": history[-3:], "secs": round(time.time() - t0)}


@app.local_entrypoint()
def main(data: str = "perc/data/v1", out: str = "perc/models/r34_a", backbone: str = "resnet34", epochs: int = 24,
         batch: int = 32, lr: float = 6e-4, limit: int = 0, init: str = "", strong: bool = False):
    print(train.remote(data, out, backbone, epochs, batch, lr, limit, 0.03, init, strong))
