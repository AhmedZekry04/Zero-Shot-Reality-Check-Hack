"""Private 96x54 RGB heatmap diagnostic using supervised object and gripper landmarks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rc_engine.tasks import builtin_catalog
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from policy.camera_geometry import SIDE, project, triangulate
from policy.keypoints import decode
from policy.net import CameraEncoder
from policy.skills import TABLE_Z, palm_kinematics
from tools.independent_bc.replay import verify_engine
from tools.independent_bc.spatial_sensitivity import write_rows


def label_cameras(seed):
    """True extrinsics are used exclusively to construct 2D labels."""
    env = builtin_catalog().make("bolt_to_tray")
    env.configure_episode("three_view", 1200, None)
    env.render = False
    try:
        env.reset(seed, {"profile": "public"})
        cams = []
        for name in ("left", "right"):
            i = env.model.camera(name).id
            if env.model.cam_bodyid[i] != 0 or env.model.cam_mode[i] != 0:
                raise ValueError(f"{name} camera is not fixed to the world")
            cams.append(np.r_[env.data.cam_xpos[i], env.data.cam_xmat[i], env.model.cam_fovy[i]])
        return cams
    finally:
        env.close()


def samples(root, path):
    with np.load(path) as d, np.load(root / "input" / path.name) as prepared:
        seed = int(d["seed"][0])
        np.testing.assert_array_equal(d["seed"], prepared["eps"])
        relative = d["relative_mm"]
        obj = prepared["poses"][:, :3]
        points = np.stack([obj, obj - relative / 1000], axis=1)
        coords, inside = zip(*(project(points, c) for c in label_cameras(seed)), strict=True)
        xy, valid = np.stack(coords, axis=1), np.stack(inside, axis=1)
        # Prepared camera order is wrist, left, right. Only the two side RGB views enter the net.
        imgs = np.stack(np.split(prepared["imgs"][..., 3:], 2, axis=-1), axis=1)
        joints = prepared["states"][:, :7]
        frames = [palm_kinematics(q[:6]) for q in joints]
        return dict(seed=seed, split=d["split"].item(), kind=d["kind"].item(), approach=d["approach"],
                    obj_base=obj + [0, 0, TABLE_Z], opening=joints[:, 6],
                    palm=np.array([f[0] for f in frames]), rotation=np.array([f[1] for f in frames]),
                    imgs=imgs, target=relative, xy=xy.astype(np.float32), valid=valid)


def pilot_samples(root):
    manifest = Path(__file__).resolve().parents[2] / "docs" / "independent_bc_clean_pilot.json"
    episodes = []
    for split, rows in json.loads(manifest.read_text())["splits"].items():
        for row in rows:
            ep = samples(root, root / "spatial1" / f"{row['seed']}.npz")
            if (ep["seed"], ep["split"]) != (row["seed"], split):
                raise ValueError("feature cache disagrees with the accepted pilot split")
            episodes.append(ep)
    return sorted(episodes, key=lambda ep: ep["seed"])


def maps(model, images):
    n = len(images)
    rgb = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
    scores = model(rgb)
    return scores.reshape(n, 2, 2, *scores.shape[-2:])


def relative_position(xy):
    # Inference uses the published, fixed nominal rig. Translation of the rig's base frame cancels.
    points = [triangulate(xy[:, k], SIDE, np.ones(2)) for k in range(2)]
    if any(v is None for v in points):
        return np.full(3, np.nan)
    return 1000 * (points[0] - points[1])


def gripper_terms(ep):
    g = ep["opening"]
    return np.column_stack([np.ones_like(g), g, g*g])


def fit_pad_offset(episodes):
    # Learn the palm-frame pad offset as a function of opening using only training labels.
    terms, offsets = [], []
    for ep in episodes:
        if ep["split"] == "train":
            pad = ep["obj_base"] - ep["target"] / 1000
            offsets.append(np.einsum("nji,nj->ni", ep["rotation"], pad - ep["palm"]))
            terms.append(gripper_terms(ep))
    return np.linalg.lstsq(np.concatenate(terms), np.concatenate(offsets), rcond=None)[0]


def evaluate(model, episodes, out, device):
    rows = []
    model.eval()
    offset = fit_pad_offset(episodes)
    with torch.inference_mode():
        for ep in episodes:
            pred = np.concatenate([decode(maps(model, batch.to(device))).cpu().numpy()
                                   for batch in torch.from_numpy(ep["imgs"]).split(32)])
            pad = ep["palm"] + np.einsum("nij,nj->ni", ep["rotation"], gripper_terms(ep) @ offset)
            for mode, pixels in (("rgb", pred), ("rgb_fk", pred), ("label_ceiling", ep["xy"]),
                                 ("label_fk", ep["xy"])):
                obj = [triangulate(coords[:, 0], SIDE, np.ones(2)) for coords in pixels]
                obj = np.stack([p if p is not None else np.full(3, np.nan) for p in obj])
                xyz = ((obj - pad) * 1000 if mode.endswith("_fk")
                       else np.stack([relative_position(row) for row in pixels]))
                err = np.linalg.norm(xyz - ep["target"], axis=1)
                finite = np.isfinite(err)
                pixel_err = np.linalg.norm((pixels - ep["xy"]) * [96, 54], axis=-1)
                for subset, mask in (("all", np.ones(len(err), bool)), ("approach", ep["approach"]),
                                     ("reset", np.arange(len(err)) == 0)):
                    row = dict(seed=ep["seed"], split=ep["split"], kind=ep["kind"], method=mode,
                               subset=subset, ticks=int(mask.sum()), reconstructed=int((finite & mask).sum()),
                               mean_dist_mm=err[finite & mask].mean() if (finite & mask).any() else None,
                               object_dist_mm=np.nanmean(np.linalg.norm(obj[mask] - ep["obj_base"][mask], axis=1)) * 1000,
                               fk_pad_error_mm=np.linalg.norm((pad[mask] - ep["obj_base"][mask]) * 1000
                                                              + ep["target"][mask], axis=1).mean())
                    for k, landmark in enumerate(("object", "pads")):
                        valid = ep["valid"][mask, :, k]
                        row[landmark + "_pixel_error"] = pixel_err[mask, :, k][valid].mean() if valid.any() else None
                    rows.append(row)
    write_rows(out / "localisation.csv", rows)


def run(root, cache, out, weights=None):
    verify_engine()
    out.mkdir(parents=True, exist_ok=False)
    episodes = [samples(root, path) for path in sorted(cache.glob("*.npz"))]
    train = [ep for ep in episodes if ep["split"] == "train"]
    assert len(train) == 10 and len(episodes) == 18 and len({ep["seed"] for ep in episodes}) == 18
    imgs, xy, valid = [torch.from_numpy(np.concatenate([ep[k] for ep in train])) for k in ("imgs", "xy", "valid")]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = nn.Sequential(CameraEncoder().trunk, nn.Conv2d(64, 2, 1)).to(device)
    if weights:
        model.load_state_dict(load_file(str(weights)))
        evaluate(model, episodes, out, device)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    steps = 600
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    for step in range(steps):
        ix = rng.integers(len(imgs), size=16)
        scores = maps(model, imgs[ix].to(device))
        mask = valid[ix].to(device)
        selected = scores[mask]
        logp = selected.flatten(1).log_softmax(1).reshape_as(selected)
        grid = (2 * xy[ix].to(device)[mask] - 1)[:, None, None]
        loss = -F.grid_sample(logp[:, None], grid, padding_mode="border", align_corners=False).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(step + 1, float(loss.detach()), flush=True)
    save_file({k: t.cpu() for k, t in model.state_dict().items()}, str(out / "diagnostic_heatmaps.safetensors"))
    evaluate(model, episodes, out, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--weights", type=Path, help="score an existing heatmap model without refitting it")
    a = p.parse_args()
    run(a.root, a.cache, a.out, a.weights)
