"""Matched landmark-only fits using pilot images and an optional training-only subset of PR #9 scenes."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from policy.camera_geometry import SIDE
from policy.keypoints import decode
from policy.net import CameraEncoder
from tools.independent_bc.calibration_audit import reconstruct
from tools.independent_bc.replay import verify_engine
from tools.independent_bc.spatial_localiser import maps, pilot_samples
from tools.independent_bc.spatial_sensitivity import write_rows


KINDS = ("bolt", "washer")


def arrays(imgs, xy, mask):
    return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (imgs, xy.astype(np.float32), mask))


def pilot_targets(ep):
    n = len(ep["imgs"])
    xy = np.zeros((n, 2, 2, 2))
    mask = np.zeros((n, 2, 2), bool)
    channel = KINDS.index(ep["kind"])
    xy[:, :, channel] = ep["xy"][:, :, 0]
    mask[:, :, channel] = ep["valid"][:, :, 0]
    return arrays(ep["imgs"], xy, mask)


def scene_targets(folder):
    data, seeds, rooms, poses = [], set(), set(), set()
    selection = json.loads((folder / "selection.json").read_text())
    for row in selection:
        path = folder / Path(row["file"]).name
        if row["shard_version"] != 2 or path.stat().st_size != row["bytes"]:
            raise ValueError(f"incompatible team shard {path}")
        with np.load(path, allow_pickle=False) as d:
            eps = d["eps"].astype(np.int64)
            if eps.min() < 70000 or eps.max() >= 80000:
                raise ValueError("outside the team's training-scene allocation")
            training = (eps * 2654435761 % 2**32) % 20 != 0
            valid = d["keypoint_in_frame"][:, 1:, :, 0] & d["keypoint_visible"][:, 1:, :, 0]
            valid &= d["visible_pixels"][:, 1:] > 0
            pix = (d["keypoint_px"][:, 1:, :, 0, :] + 0.5) / [256, 144]
            cls = d["part_class"]
            body = d["part_pose"][..., :3]
            np.testing.assert_allclose(d["keypoint_world"][..., 0, :][cls != ""], body[cls != ""], atol=1e-6)
            rgb = d["side_rgb"]
            xy = np.zeros((len(eps), 2, 2, 2))
            mask = np.zeros((len(eps), 2, 2), bool)
            for k, kind in enumerate(KINDS):
                # A single class heatmap has a unique target even in multi-instance scenes.
                ix = np.flatnonzero(training & ((cls == kind).sum(axis=1) == 1))
                part = (cls[ix] == kind).argmax(axis=1)
                labelled = valid[ix, :, part]
                xy[ix, :, k] = np.where(labelled[..., None], pix[ix, :, part], 0)
                mask[ix, :, k] = labelled
                if kind == "bolt":
                    poses.update(d["part_state"][ix, part][labelled.any(axis=1)].tolist())
            use = mask.any(axis=(1, 2))
            if not use.any():
                continue
            resized = np.array(
                [
                    [
                        np.asarray(Image.fromarray(im).resize((96, 54), Image.Resampling.BILINEAR))
                        for im in pair
                    ]
                    for pair in rgb[use]
                ]
            )
            seeds.update(eps[use].tolist())
            rooms.update(d["room"][use].tolist())
            data.append(arrays(resized, xy[use], mask[use]))
    combined = tuple(map(torch.cat, zip(*data, strict=True)))
    return combined, dict(
        seeds=sorted(seeds),
        frames=len(combined[0]),
        rooms=sorted(rooms),
        bolt_states=sorted(poses),
        labelled_views=combined[2].sum(dim=(0, 1)).tolist(),
    )


def fit(pilot, extra):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = nn.Sequential(CameraEncoder().trunk, nn.Conv2d(64, 2, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=5e-5)
    for step in range(600):
        # Same pilot half-batch in both runs. The other half draws from pilot or independent scenes.
        i = rng.integers(len(pilot[0]), size=8)
        j = rng.integers(len(extra[0]), size=8)
        imgs, xy, valid = [torch.cat((p[i], e[j])) for p, e in zip(pilot, extra, strict=True)]
        scores = maps(model, imgs)[valid]
        logp = scores.flatten(1).log_softmax(1).reshape_as(scores)
        grid = (2 * xy[valid] - 1)[:, None, None]
        loss = -F.grid_sample(logp[:, None], grid, padding_mode="border", align_corners=False).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(step + 1, loss.item(), flush=True)
    return model.eval()


@torch.inference_mode()
def predictions(model, imgs, instruction):
    (kind,) = (i for i, word in enumerate(KINDS) if re.search(rf"\b{word}\b", instruction.lower()))
    return np.concatenate(
        [decode(maps(model, b))[:, :, kind].numpy() for b in torch.from_numpy(imgs).split(32)]
    )


def run(root, scenes, bench, out):
    verify_engine()
    out.mkdir(exist_ok=False, parents=True)
    episodes = pilot_samples(root)
    train = [pilot_targets(ep) for ep in episodes if ep["split"] == "train"]
    pilot = tuple(map(torch.cat, zip(*train, strict=True)))
    extra = pilot
    if scenes:
        extra, selection = scene_targets(scenes)
        (out / "selection.json").write_text(json.dumps(selection, indent=2))
    model = fit(pilot, extra)
    save_file(model.state_dict(), str(out / "localiser.safetensors"))
    rigs = json.loads(bench.read_text())
    rows = []
    for ep in episodes:
        if ep["split"] != "dev":
            continue
        with np.load(root / "input" / f"{ep['seed']}.npz") as d:
            xy = predictions(model, ep["imgs"], str(d["instr"][0]))
        for name, rig in [("nominal", SIDE), ("bench_rgb", np.array(rigs[str(ep["seed"])]["side_rig"]))]:
            points = reconstruct(xy, rig)
            err = 1000 * np.linalg.norm(points - ep["obj_base"], axis=1)
            for subset, mask in [("approach", ep["approach"]), ("reset", np.arange(len(err)) == 0)]:
                valid = np.isfinite(err) & mask
                pixel = np.linalg.norm((xy - ep["xy"][:, :, 0]) * [96, 54], axis=-1)
                rows.append(
                    dict(
                        seed=ep["seed"],
                        kind=ep["kind"],
                        rig=name,
                        subset=subset,
                        ticks=int(mask.sum()),
                        reconstructed=int(valid.sum()),
                        mean_mm=err[valid].mean() if valid.any() else None,
                        max_mm=err[valid].max() if valid.any() else None,
                        within_1mm=int((err[mask] <= 1).sum()),
                        within_5mm=int((err[mask] <= 5).sum()),
                        pixel_error=pixel[mask][ep["valid"][mask, :, 0]].mean(),
                    )
                )
    write_rows(out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bench", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--scenes", type=Path)
    a = p.parse_args()
    run(a.root, a.scenes, a.bench, a.out)
