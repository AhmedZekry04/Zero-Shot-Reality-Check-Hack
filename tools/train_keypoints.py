"""Train heatmap and camera-calibration heads; score observation-only triangulation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from infra.recording_schema import PHASES, archive_paths
from policy.camera_geometry import calibrated_rig, project, side_corrections
from policy.keypoints import KeypointNet, decode, keypoint_loss, reconstruct
from tools.train_pose import parts_for

MODES = ("home", "held", "preinsert", "goal")


def labels(path, parts):
    with np.load(path) as shard:
        if "part_pose" in shard:
            return recorder_labels(shard, parts)
        names = shard["part_id"]
        scenes = len(names)
        poses = np.concatenate((shard["current_pose"], shard["goal_pose"][:, None]), axis=1)
        images = np.concatenate((shard["images"], shard["goal"][:, None]), axis=1)
        cameras = np.concatenate((shard["camera"], shard["goal_camera"][:, None]), axis=1)
        valid = np.c_[shard["valid"], np.ones(scenes, dtype=bool)].ravel()
        joints = np.pad(shard["joints"], ((0, 0), (0, 1), (0, 0)))
        clutter = shard["clutter_id"]
        kind = shard["kind"]
    xyz = np.zeros((scenes, 4, len(parts), 3), dtype=np.float32)
    axis = np.zeros_like(xyz)
    present = np.zeros(xyz.shape[:-1], dtype=bool)
    ignore = np.zeros((scenes, 4, 3, len(parts), 3), dtype=bool)
    distance = np.full(len(parts), 0.035, dtype=np.float32)
    for i, name in enumerate(parts):
        batch, slot = np.where(names == name)
        if len(np.unique(batch)) != len(batch):
            raise ValueError(f"{path}: duplicate targets with SKU {name}")
        values = poses[batch, :, slot]
        xyz[batch, :, i] = values[..., :3]
        bolt = name.startswith("bolt_")
        direction = values[..., 3:].reshape(-1, 4, 3, 3)[..., 0 if bolt else 2]
        if not bolt:
            direction *= np.where(direction[..., 2:] < 0, -1, 1)
        else:
            distance[i] = int(name.rsplit("x", 1)[1]) / 2000
        axis[batch, :, i] = direction
        present[batch, :, i] = True
        ignore[:, :, :, i] = (np.any(clutter == name, axis=1)[:, None] & ~present[:, :, i])[..., None, None]
    anchors = np.stack((xyz, xyz - distance[None, None, :, None] * axis,
                        xyz + distance[None, None, :, None] * axis), axis=-2)
    xy = np.empty((*ignore.shape, 2), dtype=np.float32)
    visible = np.empty_like(ignore)
    for b in range(scenes):
        for mode in range(4):
            for view in range(3):
                xy[b, mode, view], inside = project(anchors[b, mode], cameras[b, mode, view])
                visible[b, mode, view] = inside & present[b, mode, :, None]
    unsupported = (~np.isin(names, parts)) & (names != "")
    miss = np.stack([((kind == label) & unsupported).sum(axis=1) for label in ("bolt", "nut", "washer")], -1)
    misses = np.repeat(miss, 4, axis=0)[valid]
    samples = dict(images=images, joints=joints, xyz=xyz, axis=axis, present=present, ignore=ignore,
                   xy=xy, visible=visible, corrections=side_corrections(cameras).astype(np.float32))
    return {**{key: value.reshape(-1, *value.shape[2:])[valid] for key, value in samples.items()},
            "mode": np.tile(np.arange(4), scenes)[valid], "unsupported": misses}


def recorder_labels(shard, parts):
    import mujoco
    from rc_engine.cell import BASE_Z

    names, poses, clutter = (shard[key] for key in ("part_id", "part_pose", "part_clutter"))
    images = np.stack(np.split(shard["imgs"], 3, axis=-1), axis=1)[:, [1, 0, 2]]
    cameras = shard["camera"][:, [1, 0, 2]]
    cameras[..., 2] -= BASE_Z
    n = len(names)
    xyz = np.zeros((n, len(parts), 3), dtype=np.float32)
    axis = np.zeros_like(xyz)
    present = np.zeros(xyz.shape[:-1], dtype=bool)
    ignore = np.zeros_like(present)
    dist = np.full(len(parts), 0.035, dtype=np.float32)
    for k, name in enumerate(parts):
        batch, slot = np.where((names == name) & ~clutter)
        if len(np.unique(batch)) != len(batch):
            raise ValueError(f"multiple target instances of {name} in a single recorder frame")
        xyz[batch, k] = poses[batch, slot, :3] - [0, 0, BASE_Z]
        bolt = name.startswith("bolt_")
        for b, s in zip(batch, slot, strict=True):
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, poses[b, s, 3:].astype(float))
            direction = rot.reshape(3, 3)[:, 0 if bolt else 2]
            axis[b, k] = -direction if not bolt and direction[2] < 0 else direction
        if bolt:
            dist[k] = int(name.rsplit("x", 1)[1]) / 2000
        present[batch, k] = True
        ignore[:, k] = np.any((names == name) & clutter, axis=1) & ~present[:, k]
    anchors = np.stack((xyz, xyz - dist[None, :, None] * axis, xyz + dist[None, :, None] * axis), axis=-2)
    pixels = np.empty((n, 3, len(parts), 3, 2), dtype=np.float32)
    visible = np.empty(pixels.shape[:-1], dtype=bool)
    for b in range(n):
        for c in range(3):
            pixels[b, c], inside = project(anchors[b], cameras[b, c])
            visible[b, c] = inside & present[b, :, None]
    phase = np.asarray(PHASES)[shard["phase"]]
    mode = np.where(np.isin(phase, ("lower", "insert")), 2, np.isin(phase, ("lift", "carry")).astype(int))
    unknown = ~np.isin(names, parts) & ~clutter
    unsupported = np.stack([(unknown & np.char.startswith(names, shape + "_")).sum(axis=1)
                            for shape in ("bolt", "nut", "washer")], axis=-1)
    return dict(images=images, joints=shard["props"][:, :6], xyz=xyz, axis=axis, present=present,
                xy=pixels, visible=visible, ignore=np.broadcast_to(ignore[:, None, :, None], visible.shape).copy(),
                corrections=side_corrections(cameras).astype(np.float32), mode=mode, unsupported=unsupported)


def read_split(root, parts):
    samples = [labels(shard, parts) for shard in archive_paths(root)]
    if not samples:
        raise ValueError(f"no keypoint shards in {root}")
    return {k: torch.from_numpy(np.concatenate([d[k] for d in samples])) for k in samples[0]}


@torch.inference_mode()
def evaluate(model, data, parts, device):
    model.eval()
    result = {}
    shape = ("bolt", "nut", "washer")
    for mode in MODES:
        result[mode] = {kind: {"labels": 0, "detected": 0, "predicted": 0, "mm": [], "deg": []} for kind in shape}
    for index in torch.arange(len(data["images"])).split(32):
        maps, presence, corrections = model(data["images"][index].to(device))
        for i, xy, ps, correction in zip(index, decode(maps).cpu().numpy(), presence.sigmoid().cpu().numpy(),
                                         corrections.cpu().numpy(), strict=True):
            mode = MODES[data["mode"][i]]
            camera = calibrated_rig(data["joints"][i].numpy(), correction)
            score, xyz, axis = reconstruct(xy, ps, camera, goal=mode == "goal")
            for kind, missing in zip(shape, data["unsupported"][i], strict=True):
                result[mode][kind]["labels"] += int(missing)
            for k, part in enumerate(parts):
                kind = part.split("_", 1)[0]
                row = result[mode][kind]
                supported = bool(data["present"][i, k])
                row["labels"] += int(supported)
                if score[k] < 0.5 or bool(data["ignore"][i, :, k].all()):
                    continue
                row["predicted"] += 1
                if not supported:
                    continue
                row["detected"] += 1
                row["mm"].append(float(np.linalg.norm(xyz[k] - data["xyz"][i, k].numpy()) * 1000))
                cosine = float(axis[k] @ data["axis"][i, k].numpy())
                if kind != "bolt":
                    cosine = abs(cosine)
                row["deg"].append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    for rows in result.values():
        for row in rows.values():
            row["recall"] = row["detected"] / row["labels"] if row["labels"] else None
            row["precision"] = row["detected"] / row["predicted"] if row["predicted"] else None
            for source, unit in (("mm", "mm"), ("deg", "axis_deg")):
                values = row.pop(source)
                row[f"median_{unit}"], row[f"p90_{unit}"] = np.quantile(values, [0.5, 0.9]).tolist() if values else (None, None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "heldout", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    if args.train.resolve() == args.heldout.resolve() or min(args.steps, args.batch) < 1:
        parser.error("require separate train and heldout roots and positive steps/batch")
    torch.manual_seed(0)
    started = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = parts_for(args.train)
    train = read_split(args.train, parts)
    model = KeypointNet(len(parts)).to(device)
    counts = {name: int((train["mode"] == i).sum()) for i, name in enumerate(MODES)}
    if not counts["held"] or not counts["preinsert"]:
        raise ValueError("training data contains no held or pre-insert observations")
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=5e-5)
    print(f"Keypoints: {counts} ({len(parts)} SKUs) on {device}", flush=True)
    for step in range(1, args.steps + 1):
        index = torch.randint(len(train["images"]), (args.batch,))
        images, xy, visible, ignore, corrections = (train[k][index].to(device)
                                                    for k in ("images", "xy", "visible", "ignore", "corrections"))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda" and torch.cuda.is_bf16_supported()):
            maps, confidence, delta = model(images)
            loss = keypoint_loss(maps, confidence, xy, visible, ignore)
            loss += F.smooth_l1_loss(delta[:, [0, 2]], corrections)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1 or step == args.steps:
            print(f"Keypoint step {step}: loss={loss.item():.4f}", flush=True)
    del train
    train_s = time.monotonic() - started
    heldout = read_split(args.heldout, parts)
    report = {"method": "keypoints-v2", "parts": parts, "train_samples": counts,
              "heldout_samples": {name: int((heldout["mode"] == i).sum()) for i, name in enumerate(MODES)},
              "train_s": train_s, "steps": args.steps, "batch": args.batch, "metrics": evaluate(model, heldout, parts, device)}
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({key: value.detach().cpu() for key, value in model.state_dict().items()}, str(args.out / "pose.safetensors"))
    (args.out / "pose.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
