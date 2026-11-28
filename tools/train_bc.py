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

from policy.goal_net import GOAL_ARCHES, make_network
from policy.net import CHUNK, HOME_Q, MAX_STEP, instruction_features


def load(paths, uses_goal=False):
    columns = {k: [] for k in ("imgs", "props", "acts", "eps", "instr")}
    goals = []
    offset = 0
    for path in paths:
        with np.load(path) as data:
            seeds, local_ids = np.unique(data["eps"], return_inverse=True)
            for k in ("imgs", "props", "acts", "instr"):
                columns[k].append(data[k])
            columns["eps"].append(offset + local_ids)
            if uses_goal:
                if "goals" not in data or "goal_eps" not in data:
                    raise ValueError(f"{path}: rerecord with --goal-views")
                by_seed = dict(zip(data["goal_eps"], data["goals"], strict=True))
                goals.append(np.stack([by_seed[seed] for seed in seeds]))
            offset += len(seeds)
    result = {key: np.concatenate(value) for key, value in columns.items()}
    if uses_goal:
        result["goals"] = np.concatenate(goals)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory of expert .npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--exec-steps", type=int, default=4)
    ap.add_argument("--arch", default="bc", choices=("bc", *GOAL_ARCHES))
    a = ap.parse_args()
    np.random.seed(0)
    torch.manual_seed(0)
    files = sorted(glob.glob(f"{a.data}/*.npz"))
    if not files:
        ap.error("no demo .npz files found")
    uses_goal = a.arch in GOAL_ARCHES
    d = load(files, uses_goal=uses_goal)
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
    if len(uniq) < 2:
        ap.error("need at least two retained demonstrations for the episode-level split")
    val_eps = set(np.random.default_rng(0).choice(uniq, max(1, len(uniq) // 20), replace=False).tolist())
    val = np.array([e in val_eps for e in eps])
    tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"files {len(files)} samples {n} (train {len(tr_idx)}, val {len(va_idx)}) episodes {len(uniq)} "
          f"device {dev}", flush=True)
    x_img = torch.from_numpy(imgs)                       # N x 54 x 96 x 9 uint8 (CPU)
    x_prop, y = torch.from_numpy(prop), torch.from_numpy(targets)
    x_goal = torch.from_numpy(d["goals"]) if uses_goal else None

    def frames_to_device(frames):
        return frames.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0

    def batch(idx, augment):
        im = frames_to_device(x_img[idx])
        goals = (frames_to_device(x_goal[eps[idx.numpy()]]),) if x_goal is not None else ()
        if augment:
            b = im.shape[0]
            gain = 0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=dev)
            bias = 0.08 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
            dx, dy = np.random.randint(0, 9, 2)
            im, *goals = [F.pad(view * gain + bias, (4, 4, 4, 4), mode="replicate")[
                :, :, dy:dy + im.shape[-2], dx:dx + im.shape[-1]].clamp(0, 1) for view in (im, *goals)]
        return im, x_prop[idx].to(dev), y[idx].to(dev), goals

    net = make_network(a.arch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for it in range(1, a.steps + 1):
        idx = torch.from_numpy(np.random.choice(tr_idx, a.batch))
        im, pr, tg, goals = batch(idx, True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda" and torch.cuda.is_bf16_supported()):
            out = net(im, pr, *goals)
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
                vi = torch.from_numpy(va_idx[:: max(1, len(va_idx) // 2048)])
                predictions, truth = [], []
                for subset in vi.split(a.batch):
                    vim, vpr, vtg, vgoals = batch(subset, False)
                    predictions.append(net(vim, vpr, *vgoals))
                    truth.append(vtg)
                vo, vtg = torch.cat(predictions), torch.cat(truth)
                vmae = (vo[..., :6] - vtg[..., :6]).abs().mean().item() * MAX_STEP
                vgrip = ((vo[..., 6] >= 0.5).float() == (vtg[..., 6] >= 0.5).float()).float().mean().item()
            net.train()
            print(f"step {it:6d} loss {loss.item():.4f} | val joint MAE {vmae * 1000:.2f} mrad/step, "
                  f"gripper acc {vgrip:.3f} | {time.time() - t0:.0f}s", flush=True)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps({"arch": a.arch, "chunk": CHUNK, "exec_steps": a.exec_steps,
                                                     "train_steps": a.steps, "samples": int(n),
                                                     "episodes": int(len(uniq))}, indent=1))
    print("saved", sorted(p.name for p in out_dir.iterdir()), flush=True)


if __name__ == "__main__":
    main()
