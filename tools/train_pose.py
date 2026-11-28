"""Train the visual pose estimator and evaluate it on a separate held-out split."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from infra.recording_schema import archive_paths
from policy.pose_net import PoseNet

MODES = ("home", "wrist_repositioned", "goal")
KINDS = ("bolt", "nut", "washer")


def recorder_pose_rows(shard, part_ids, path):
    import mujoco
    from rc_engine.cell import BASE_Z

    names, clutter, poses = (shard[key] for key in ("part_id", "part_clutter", "part_pose"))
    images = np.stack(np.split(shard["imgs"], 3, axis=-1), axis=1)[:, [1, 0, 2]]
    mode = (shard["step"] != 0).astype(np.int64)
    xyz = np.zeros((len(names), len(part_ids), 3), dtype=np.float32)
    axis = np.zeros_like(xyz)
    seen = np.zeros(xyz.shape[:-1], dtype=bool)
    ignore = np.zeros_like(seen)
    rotation = np.empty(9)
    for k, name in enumerate(part_ids):
        match = names == name
        batch, slot = np.where(match & ~clutter)
        if len(np.unique(batch)) != len(batch):
            raise ValueError(f"{path}: more than one instance of {name} in a frame")
        xyz[batch, k] = poses[batch, slot, :3] - [0, 0, BASE_Z]
        for b, s in zip(batch, slot, strict=True):
            mujoco.mju_quat2Mat(rotation, poses[b, s, 3:].astype(np.float64))
            axis[b, k] = rotation.reshape(3, 3)[:, 0 if name.startswith("bolt_") else 2]
        seen[batch, k] = True
        ignore[:, k] = (match & clutter).any(axis=1) & ~seen[:, k]
    unknown = ~np.isin(names, part_ids) & ~clutter
    unsupported = np.column_stack([(unknown & np.char.startswith(names, kind + "_")).sum(axis=1)
                                   for kind in KINDS])
    # The goal triplet has seat targets, not complete per-part poses at image capture.
    return dict(images=images, joints=shard["props"][:, :6], goal=np.zeros(len(names), dtype=bool),
                xyz=xyz, axis=axis, seen=seen, ignore=ignore, mode=mode), unsupported


def read_split(root, part_ids):
    rows = defaultdict(list)
    unsupported = defaultdict(int)
    for path in archive_paths(root):
        with np.load(path) as shard:
            if "part_pose" in shard:
                samples, misses = recorder_pose_rows(shard, part_ids, path)
                for i, mode in enumerate(MODES):
                    for k, kind in enumerate(KINDS):
                        unsupported[mode, kind] += int(misses[samples["mode"] == i, k].sum())
                for name, value in samples.items():
                    rows[name].append(value)
                continue
            names = shard["part_id"]
            n = len(names)
            images = np.concatenate((shard["images"], shard["goal"][:, None]), axis=1).reshape(
                n * 3, *shard["goal"].shape[1:])
            joints = np.pad(shard["joints"], ((0, 0), (0, 1), (0, 0))).reshape(n * 3, 6)
            is_goal = np.tile([False, False, True], n)
            xyz = np.zeros((n, 3, len(part_ids), 3), dtype=np.float32)
            axis = np.zeros_like(xyz)
            kinds = shard["kind"]
            seen = np.zeros((n, 3, len(part_ids)), dtype=bool)
            ignore = np.zeros_like(seen)
            clutter = shard["clutter_id"] if "clutter_id" in shard else np.empty((n, 0), dtype=str)
            poses = np.stack((shard["pose"], shard["pose"], shard["goal_pose"]), axis=1)
            for k, name in enumerate(part_ids):
                scene, slot = np.where(names == name)
                if len(set(scene)) != len(scene):
                    raise ValueError(f"{path}: more than one instance of {name} in a scene")
                labels = poses[scene, :, slot]
                xyz[scene, :, k] = labels[..., :3]
                rotation = labels[..., 3:].reshape(-1, 3, 3, 3)
                axis[scene, :, k] = rotation[..., 0 if name.startswith("bolt_") else 2]
                seen[scene, :, k] = True
                ignore[:, :, k] = np.any(clutter == name, axis=1)[:, None] & ~seen[:, :, k]
            for kind in KINDS:
                count = int(np.sum((kinds == kind) & ~np.isin(names, part_ids)))
                for mode in MODES:
                    unsupported[mode, kind] += count
            for name, value in (("images", images), ("joints", joints), ("goal", is_goal),
                                ("mode", np.tile(np.arange(3), n)),
                                ("xyz", xyz.reshape(n * 3, len(part_ids), 3)),
                                ("axis", axis.reshape(n * 3, len(part_ids), 3)),
                                ("seen", seen.reshape(n * 3, len(part_ids))),
                                ("ignore", ignore.reshape(n * 3, len(part_ids)))):
                rows[name].append(value)
    if not rows:
        raise ValueError(f"no pose shards in {root}")
    return {key: torch.from_numpy(np.concatenate(value)) for key, value in rows.items()}, unsupported


def parts_for(root):
    parts = set()
    for path in archive_paths(root):
        with np.load(path) as shard:
            names = shard["part_id"]
            parts.update(names[~shard["part_clutter"]] if "part_clutter" in shard else names.ravel())
    return sorted(parts - {""})


def outputs(model, data, idx, dev, augment=False):
    images, joints, goal = (data[key][idx].to(dev) for key in ("images", "joints", "goal"))
    if augment:
        shape = (len(idx), 3, 1, 1, 1)
        gain = torch.rand(shape, device=dev) * 0.3 + 0.85
        bias = torch.randn(shape, device=dev) * 7
        images = (images * gain + bias).clamp_(0, 255).to(torch.uint8)
    return model(images, joints, goal)


def alignment(axis, target, is_bolt):
    dot = (axis * target).sum(dim=-1).clamp(-1, 1)
    return torch.where(is_bolt, dot, dot.abs())


@torch.inference_mode()
def metrics(model, data, part_ids, unsupported, dev):
    model.eval()
    rows = defaultdict(list)
    is_bolt = torch.tensor([name.startswith("bolt_") for name in part_ids])
    for idx in torch.arange(len(data["images"])).split(64):
        logits, xyz, axis = (value.cpu() for value in outputs(model, data, idx, dev))
        mm = (xyz - data["xyz"][idx]).norm(dim=-1) * 1000
        degrees = torch.rad2deg(torch.acos(alignment(axis, data["axis"][idx], is_bolt)))
        for i, mode in enumerate(MODES):
            mask = data["mode"][idx] == i
            for kind in KINDS:
                columns = torch.tensor([name.startswith(kind + "_") for name in part_ids])
                seen = data["seen"][idx] & mask[:, None] & columns
                predicted = (logits >= 0) & ~data["ignore"][idx] & mask[:, None] & columns
                rows[mode, kind].append((mm[seen], degrees[seen], (seen & predicted).sum().item(),
                                         predicted.sum().item()))
    result = {}
    for (mode, kind), samples in rows.items():
        mm, degrees, correct, predicted = zip(*samples)
        mm, degrees = torch.cat(mm), torch.cat(degrees)
        total, correct, predicted = len(mm) + unsupported[mode, kind], sum(correct), sum(predicted)
        result.setdefault(mode, {})[kind] = {
            "labels": total, "supported_labels": len(mm), "detected": correct,
            "recall": correct / total if total else None,
            "precision": correct / predicted if predicted else None,
            "median_mm": mm.median().item() if len(mm) else None,
            "p90_mm": mm.quantile(0.9).item() if len(mm) else None,
            "median_axis_deg": degrees.median().item() if len(degrees) else None,
            "p90_axis_deg": degrees.quantile(0.9).item() if len(degrees) else None,
        }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--heldout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    if args.steps < 1 or args.batch < 1 or args.train.resolve() == args.heldout.resolve():
        ap.error("require separate train/heldout splits and positive steps/batch")
    started = time.monotonic()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = parts_for(args.train)
    data, _ = read_split(args.train, vocab)
    model = PoseNet(len(vocab)).to(dev)
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, fused=dev == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=5e-5)
    is_bolt = torch.tensor([name.startswith("bolt_") for name in vocab], device=dev)
    n = len(data["images"])
    scenes = int((data["mode"] == 0).sum())
    supports_goal = False
    print(f"Pose training: {scenes} scenes, {n} triplets, {len(vocab)} SKUs, {dev}", flush=True)
    for step in range(1, args.steps + 1):
        idx = torch.randint(n, (args.batch,))
        supports_goal = supports_goal or bool(data["goal"][idx].any())
        xyz, axis, seen = (data[key][idx].to(dev) for key in ("xyz", "axis", "seen"))
        labeled = ~data["ignore"][idx].to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_bf16):
            logits, pred_xyz, pred_axis = outputs(model, data, idx, dev, augment=True)
            location = F.smooth_l1_loss(pred_xyz[seen] * 10, xyz[seen] * 10)
            orientation = (1 - alignment(pred_axis, axis, is_bolt)[seen]).mean()
            detection = F.binary_cross_entropy_with_logits(logits[labeled], seen[labeled].float())
            loss = detection + 5 * location + orientation
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            print(f"pose step {step} loss={loss.item():.4f}", flush=True)
    train_s = time.monotonic() - started
    del data
    heldout, unsupported = read_split(args.heldout, vocab)
    scored = metrics(model, heldout, vocab, unsupported, dev)
    result = {"parts": vocab, "supports_goal": supports_goal,
              "train_scenes": scenes, "heldout_scenes": int((heldout["mode"] == 0).sum()),
              "train_s": train_s, "steps": args.steps, "batch": args.batch,
              "gpu": torch.cuda.get_device_name() if dev == "cuda" else None, "metrics": scored}
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({name: value.detach().cpu() for name, value in model.state_dict().items()},
              str(args.out / "pose.safetensors"))
    (args.out / "pose.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
