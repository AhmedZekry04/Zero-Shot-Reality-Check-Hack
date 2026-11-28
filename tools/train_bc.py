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


def load(paths, drop=None):
    """Concatenate expert .npz files. `drop` maps a file stem ("t2a" for t2a.npz / t2a_partNN.npz) to the
    episode ids (seeds) to leave out, e.g. failed attempts that should not be imitated."""
    import os
    import re

    drop = drop or {}
    parts = []
    for p in paths:
        d = dict(np.load(p))
        stem = re.sub(r"_part\d+$", "", os.path.basename(p)[:-4])
        if stem in drop:
            keep = ~np.isin(d["eps"], np.asarray(drop[stem]))
            d = {k: v[keep] for k, v in d.items()}
        if len(d["acts"]):
            parts.append(d)
    cat = {k: np.concatenate([d[k] for d in parts]) for k in ("imgs", "props", "acts", "eps", "instr")}
    # make episode ids unique across files
    offset, eps = 0, []
    for d in parts:
        e = d["eps"]
        eps.append(e - e.min() + offset)
        offset += int(e.max() - e.min()) + 1
    cat["eps"] = np.concatenate(eps)
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory of expert .npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--exec-steps", type=int, default=4)
    ap.add_argument("--drop", default="", help="JSON file {file_stem: [episode ids]} of episodes to leave out")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/*.npz"))
    d = load(files, json.loads(Path(a.drop).read_text()) if a.drop else None)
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
    val = np.array([e in val_eps for e in eps])
    tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"files {len(files)} samples {n} (train {len(tr_idx)}, val {len(va_idx)}) episodes {len(uniq)} "
          f"device {dev}", flush=True)
    x_img = torch.from_numpy(imgs)                       # N x 54 x 96 x 9 uint8 (CPU)
    x_prop, y = torch.from_numpy(prop), torch.from_numpy(targets)

    def batch(idx, augment):
        im = x_img[idx].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if augment:
            b = im.shape[0]
            im = im * (0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=dev)) + 0.08 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
            im = F.pad(im, (4, 4, 4, 4), mode="replicate")
            dx, dy = np.random.randint(0, 9, 2)
            im = im[:, :, dy:dy + 54, dx:dx + 96].clamp(0, 1)
        return im, x_prop[idx].to(dev), y[idx].to(dev)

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
        if it % 1000 == 0 or it == a.steps:
            net.eval()
            with torch.no_grad():
                vi_all = va_idx[:: max(1, len(va_idx) // 2048)]
                abs_err, grip_ok, count = 0.0, 0.0, 0
                for s0 in range(0, len(vi_all), 128):     # mini-batches: fits a 6 GB laptop GPU
                    vim, vpr, vtg = batch(torch.from_numpy(vi_all[s0:s0 + 128]), False)
                    vo = net(vim, vpr)
                    abs_err += (vo[..., :6] - vtg[..., :6]).abs().mean().item() * len(vim)
                    grip_ok += ((vo[..., 6] >= 0.5) == (vtg[..., 6] >= 0.5)).float().mean().item() * len(vim)
                    count += len(vim)
                vmae, vgrip = abs_err / count * MAX_STEP, grip_ok / count
            net.train()
            print(f"step {it:6d} loss {loss.item():.4f} | val joint MAE {vmae * 1000:.2f} mrad/step, "
                  f"gripper acc {vgrip:.3f} | {time.time() - t0:.0f}s", flush=True)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps({"arch": "BCNet", "chunk": CHUNK, "exec_steps": a.exec_steps,
                                                     "train_steps": a.steps, "samples": int(n),
                                                     "episodes": int(len(uniq))}, indent=1))
    print("saved", sorted(p.name for p in out_dir.iterdir()), flush=True)


if __name__ == "__main__":
    main()
