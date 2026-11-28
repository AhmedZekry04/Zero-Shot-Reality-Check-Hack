"""Train policy/net.py BCNet on expert demonstrations (tools/expert.py output), inside the judged image.

    docker run --rm --gpus all --user $(id -u):$(id -g) --tmpfs /scratch:uid=$(id -u),gid=$(id -g) \
      -e PYTHONPATH=/repo -v $REPO:/repo:ro -v $WORK:/work --entrypoint python ghcr.io/lucasucal/rc-policy:v13 \
      /repo/tools/train_bc.py --data /work/data13 --out /work/weights --steps 15000

Writes model.safetensors + config.json (load them with policy/bc.py). Not part of the policy at judging.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from policy.net import CHUNK, HOME_Q, MAX_STEP, BCNet, instruction_features


def load(paths):
    parts = [np.load(p) for p in paths]
    cat = {k: np.concatenate([d[k] for d in parts]) for k in ("imgs", "props", "acts", "eps", "instr")}
    # make episode ids unique across files
    offset, eps = 0, []
    row_offset, image_rows = 0, []
    for d in parts:
        e = d["eps"]
        eps.append(e - e.min() + offset)
        offset += int(e.max() - e.min()) + 1
        rows = d["image_indices"] if "image_indices" in d else np.arange(len(e))
        if (rows.shape != (len(d["imgs"]),) or not np.issubdtype(rows.dtype, np.integer)
                or not len(rows) or (rows < 0).any() or (rows >= len(e)).any()
                or (rows[1:] <= rows[:-1]).any()):
            raise ValueError("image_indices must identify increasing action rows, one per image")
        image_rows.append(rows.astype(np.int64) + row_offset)
        row_offset += len(e)
    cat["eps"] = np.concatenate(eps)
    cat["image_rows"] = np.concatenate(image_rows)
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory of expert .npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--exec-steps", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=1000)
    a = ap.parse_args()
    if a.log_every <= 0:
        ap.error("--log-every must be positive")
    files = sorted(glob.glob(f"{a.data}/*.npz"))
    d = load(files)
    imgs, props, acts, eps, instr = d["imgs"], d["props"], d["acts"], d["eps"], d["instr"]
    n = len(acts)
    targets = np.zeros((n, CHUNK, 7), np.float32)
    for t in range(n):
        for k in range(CHUNK):
            j = t + k
            if j < n and eps[j] == eps[t]:
                targets[t, k] = acts[j]
            else:
                targets[t, k, 6] = targets[t, k - 1, 6] if k else acts[t, 6]
    targets[:, :, :6] /= MAX_STEP
    feats = {s: instruction_features(s) for s in set(instr.tolist())}
    prop = np.concatenate([props[:, :6] - np.asarray(HOME_Q, np.float32), props[:, 6:7],
                           np.asarray([feats[s] for s in instr], np.float32)], 1).astype(np.float32)
    uniq = np.unique(eps)
    val_eps = set(np.random.default_rng(0).choice(uniq, max(1, len(uniq) // 20), replace=False).tolist())
    image_rows = d["image_rows"]
    val = np.array([e in val_eps for e in eps[image_rows]])
    tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"files {len(files)} samples {len(image_rows)} (train {len(tr_idx)}, val {len(va_idx)}) episodes {len(uniq)} "
          f"device {dev}", flush=True)
    x_img = torch.from_numpy(imgs)                       # images only, 54 x 96 x 9 uint8 (CPU)
    x_prop, y = torch.from_numpy(prop), torch.from_numpy(targets)
    x_rows = torch.from_numpy(image_rows)

    def batch(idx, augment):
        im = x_img[idx].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if augment:
            b = im.shape[0]
            im = im * (0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=dev)) + 0.08 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
            im = F.pad(im, (4, 4, 4, 4), mode="replicate")
            dx, dy = np.random.randint(0, 9, 2)
            im = im[:, :, dy:dy + 54, dx:dx + 96].clamp(0, 1)
        rows = x_rows[idx]
        return im, x_prop[rows].to(dev), y[rows].to(dev)

    net = BCNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for it in range(1, a.steps + 1):
        idx = torch.from_numpy(np.random.choice(tr_idx, a.batch))
        im, pr, tg = batch(idx, True)
        out = net(im, pr)
        loss = F.smooth_l1_loss(out[..., :6], tg[..., :6], beta=0.1) + 0.5 * F.binary_cross_entropy_with_logits(
            out[..., 6] * 4.0 - 2.0, tg[..., 6])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % a.log_every == 0 or it == a.steps:
            net.eval()
            with torch.no_grad():
                vi = torch.from_numpy(va_idx[:: max(1, len(va_idx) // 2048)])
                vim, vpr, vtg = batch(vi, False)
                vo = net(vim, vpr)
                vmae = (vo[..., :6] - vtg[..., :6]).abs().mean().item() * MAX_STEP
                vgrip = ((vo[..., 6] >= 0.5).float() == (vtg[..., 6] >= 0.5).float()).float().mean().item()
            net.train()
            print(f"step {it:6d} loss {loss.item():.4f} | val joint MAE {vmae * 1000:.2f} mrad/step, "
                  f"gripper acc {vgrip:.3f} | {time.time() - t0:.0f}s", flush=True)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps({"arch": "BCNet", "chunk": CHUNK, "exec_steps": a.exec_steps,
                                                     "train_steps": a.steps, "samples": int(len(image_rows)),
                                                     "episodes": int(len(uniq))}, indent=1))
    print("saved", sorted(p.name for p in out_dir.iterdir()), flush=True)


if __name__ == "__main__":
    main()
