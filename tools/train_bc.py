"""Train policy/net.py BCNet on expert demonstrations (tools/expert.py output), inside the judged image.

    docker run --rm --gpus all --user $(id -u):$(id -g) --tmpfs /scratch:uid=$(id -u),gid=$(id -g) \
      -e PYTHONPATH=/repo -v $REPO:/repo:ro -v $WORK:/work --entrypoint python ghcr.io/lucasucal/rc-policy:v13 \
      /repo/tools/train_bc.py --data /work/data13 --out /work/weights --steps 15000

Writes model.safetensors + config.json (load them with policy/bc.py). Not part of the policy at judging.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from infra.recording_schema import archive_paths
from policy.goal_net import GOAL_ARCHES, make_network
from policy.net import CHUNK, HOME_Q, IMG_H, IMG_W, MAX_STEP, instruction_features


def resize_frames(frames):
    if frames.shape[1:3] == (IMG_H, IMG_W):
        return frames
    return np.asarray([
        np.concatenate([np.asarray(Image.fromarray(row[..., i:i + 3]).resize((IMG_W, IMG_H), Image.BILINEAR))
                        for i in range(0, row.shape[-1], 3)], axis=-1)
        for row in frames
    ])


def load(paths, drop=None, *, uses_goal=False, dagger=False):
    """Concatenate expert shards, optionally excluding seeds by shard stem."""
    columns = {k: [] for k in ("imgs", "props", "acts", "eps", "instr", "chunk_start")}
    goals = []
    expert_used = []
    offset = 0
    for path in paths:
        with np.load(path) as data:
            episodes = data["eps"]
            stem = re.sub(r"_part\d+$", "", Path(path).stem)
            keep = ~np.isin(episodes, (drop or {}).get(stem, ()))
            if not np.any(keep):
                continue
            v2 = "step" in data or "chunk_start" in data
            seeds, local_ids = np.unique(episodes[keep], return_inverse=True)
            for k in ("imgs", "props", "acts", "instr"):
                value = data[k][keep] if not np.all(keep) else data[k]
                columns[k].append(resize_frames(value) if k == "imgs" and v2 else value)
            columns["eps"].append(offset + local_ids)
            boundaries = np.r_[True, local_ids[1:] != local_ids[:-1]]
            if v2:
                steps, stored = data["step"][keep], data["chunk_start"][keep]
                expected = boundaries | np.r_[True, np.diff(steps) != 1]
                if not np.array_equal(stored, expected):
                    raise ValueError(f"{path}: chunk boundaries do not match episode and original-step discontinuities")
                boundaries = expected
            columns["chunk_start"].append(boundaries)
            if dagger:
                expert_used.append(data["expert_used"][keep] if "expert_used" in data
                                   else np.ones(len(local_ids), dtype=bool))
            if uses_goal:
                if "goals" not in data or "goal_eps" not in data:
                    raise ValueError(f"{path}: rerecord with --goal-views")
                by_seed = dict(zip(data["goal_eps"], data["goals"], strict=True))
                value = np.stack([by_seed[seed] for seed in seeds])
                goals.append(resize_frames(value) if v2 else value)
            offset += len(seeds)
    if offset == 0:
        raise ValueError("no demonstrations remain after filtering")
    result = {key: np.concatenate(value) for key, value in columns.items()}
    if uses_goal:
        result["goals"] = np.concatenate(goals)
    if dagger:
        result["expert_used"] = np.concatenate(expert_used)
    return result


def chunk_targets(acts, eps):
    frame = np.arange(len(acts))
    boundaries = np.r_[np.flatnonzero(eps[1:] != eps[:-1]), len(acts) - 1]
    last = boundaries[np.searchsorted(boundaries, frame)]
    steps = frame[:, None] + np.arange(CHUNK)
    targets = acts[np.minimum(steps, last[:, None])].astype(np.float32)
    targets[..., :6] *= (steps <= last[:, None])[..., None] / MAX_STEP
    return targets


def chunk_label_mask(expert_used, eps):
    mask = np.ones((len(eps), CHUNK), dtype=bool)
    for k in range(1, CHUNK):
        mask[:, k] = mask[:, k - 1]
        n = len(eps) - k + 1
        if n > 0:
            mask[:n, k] &= expert_used[k - 1:] | (eps[:n] != eps[k - 1:])
    return mask


def contiguous_chunk_mask(segments):
    steps = np.arange(len(segments))[:, None] + np.arange(CHUNK)
    return (steps < len(segments)) & (segments[np.minimum(steps, len(segments) - 1)] == segments[:, None])


def schedule(opt, steps):
    if steps < 3:
        return torch.optim.lr_scheduler.ConstantLR(opt, factor=1)
    warmup_steps = max(2, round(steps * 0.05))
    return torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=warmup_steps / steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory of expert .npz files")
    ap.add_argument("--shards", help="JSON dataset manifest listing the selected files in --data")
    ap.add_argument("--dagger", type=Path, action="append", default=[],
                    help="JSON path list of corrective shards to add to the frozen demos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--exec-steps", type=int, default=4)
    ap.add_argument("--arch", default="bc", choices=("bc", *GOAL_ARCHES))
    ap.add_argument("--device-data", action="store_true", help="keep decoded uint8 data on CUDA")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--drop", default="", help="JSON file {file_stem: [episode ids]} of episodes to leave out")
    a = ap.parse_args()
    if a.steps < 1:
        ap.error("--steps must be positive")
    np.random.seed(0)
    torch.manual_seed(0)
    if a.shards:
        names = json.loads(Path(a.shards).read_text())["files"]
        if len(names) != len(set(names)) or any(Path(n).name != n or not n.endswith(".npz") for n in names):
            ap.error("--shards must list distinct .npz basenames")
        files = [Path(a.data) / n for n in names]
    else:
        files = archive_paths(a.data)
    if not files:
        ap.error("no demo .npz files found")
    uses_goal = a.arch in GOAL_ARCHES
    corrective = [Path(path) for manifest in a.dagger for path in json.loads(manifest.read_text())["files"]]
    if a.dagger and (uses_goal or not corrective or len(set(corrective)) != len(corrective)):
        ap.error("--dagger requires BC and distinct corrective shards")
    d = load(files + corrective, json.loads(Path(a.drop).read_text()) if a.drop else None,
             uses_goal=uses_goal, dagger=bool(corrective))
    imgs, props, acts, eps, instr = d["imgs"], d["props"], d["acts"], d["eps"], d["instr"]
    n = len(acts)
    segments = np.cumsum(d["chunk_start"])
    targets = chunk_targets(acts, segments)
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
    if a.device_data and dev != "cuda":
        ap.error("--device-data requires CUDA")
    if a.tf32 and dev == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    print(f"files {len(files) + len(corrective)} samples {n} (train {len(tr_idx)}, val {len(va_idx)}) episodes {len(uniq)} "
          f"device {dev}", flush=True)
    index_device = dev if a.device_data else "cpu"
    x_img = torch.from_numpy(imgs).to(index_device)
    x_prop, y = (torch.from_numpy(item).to(index_device) for item in (prop, targets))
    mask = chunk_label_mask(d["expert_used"], segments) if corrective else None
    if np.unique(segments).size != len(uniq):
        contiguous = contiguous_chunk_mask(segments)
        mask = contiguous if mask is None else mask & contiguous
    x_mask = torch.from_numpy(mask).to(index_device) if mask is not None else None
    x_goal = torch.from_numpy(d["goals"]).to(index_device) if uses_goal else None
    x_episode = torch.from_numpy(eps).to(index_device)
    del d, imgs, props, acts, eps, instr, targets, prop

    def frames_to_device(frames):
        return frames.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0

    def batch(idx, augment):
        idx = idx.to(index_device)
        im = frames_to_device(x_img[idx])
        goals = (frames_to_device(x_goal[x_episode[idx]]),) if x_goal is not None else ()
        if augment:
            b = im.shape[0]
            gain = 0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=dev)
            bias = 0.08 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
            dx, dy = np.random.randint(0, 9, 2)
            im, *goals = [F.pad(view * gain + bias, (4, 4, 4, 4), mode="replicate")[
                :, :, dy:dy + im.shape[-2], dx:dx + im.shape[-1]].clamp(0, 1) for view in (im, *goals)]
        valid = x_mask[idx].to(dev) if x_mask is not None else None
        return im, x_prop[idx].to(dev), y[idx].to(dev), goals, valid

    net = make_network(a.arch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4, fused=a.device_data)
    sched = schedule(opt, a.steps)
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    t0 = time.monotonic()
    for it in range(1, a.steps + 1):
        idx = torch.from_numpy(np.random.choice(tr_idx, a.batch))
        im, pr, tg, goals, valid = batch(idx, True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = net(im, pr, *goals)
            reduction = "mean" if valid is None else "none"
            joint = F.smooth_l1_loss(out[..., :6], tg[..., :6], beta=0.1, reduction=reduction)
            grip = F.binary_cross_entropy_with_logits(out[..., 6] * 4.0 - 2.0, tg[..., 6], reduction=reduction)
            loss = (joint + 0.5 * grip if valid is None
                    else ((joint.mean(-1) + 0.5 * grip) * valid).sum() / valid.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 1000 == 0 or it == a.steps:
            net.eval()
            with torch.no_grad():
                vi = torch.from_numpy(va_idx[:: max(1, len(va_idx) // 2048)])
                predictions, truth, valid_labels = [], [], []
                for subset in vi.split(min(a.batch, 128) if not a.device_data else a.batch):
                    vim, vpr, vtg, vgoals, vmask = batch(subset, False)
                    predictions.append(net(vim, vpr, *vgoals))
                    truth.append(vtg)
                    if vmask is not None:
                        valid_labels.append(vmask)
                vo, vtg = torch.cat(predictions), torch.cat(truth)
                if valid_labels:
                    valid = torch.cat(valid_labels)
                    vo, vtg = vo[valid], vtg[valid]
                vmae = (vo[..., :6] - vtg[..., :6]).abs().mean().item() * MAX_STEP
                vgrip = ((vo[..., 6] >= 0.5) == (vtg[..., 6] >= 0.5)).float().mean().item()
            net.train()
            print(f"step {it:6d} loss {loss.item():.4f} | val joint MAE {vmae * 1000:.2f} mrad/step, "
                  f"gripper acc {vgrip:.3f} | {time.monotonic() - t0:.0f}s", flush=True)
    loop_s = time.monotonic() - t0
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps({"arch": a.arch, "chunk": CHUNK, "exec_steps": a.exec_steps,
                                                     "train_steps": a.steps, "samples": int(n),
                                                     "episodes": int(len(uniq)), "batch": a.batch,
                                                     "loop_s": loop_s, "samples_per_s": a.steps * a.batch / loop_s,
                                                     "gpu": torch.cuda.get_device_name() if dev == "cuda" else None,
                                                     "train_peak_mib": torch.cuda.max_memory_reserved() / 2**20
                                                     if dev == "cuda" else None}, indent=1))
    print("saved", sorted(p.name for p in out_dir.iterdir()), flush=True)


if __name__ == "__main__":
    main()
