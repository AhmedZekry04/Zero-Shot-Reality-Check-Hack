"""Train small private readouts of frozen visual features for object-to-pad-midpoint XYZ."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tools.independent_bc.spatial_sensitivity import write_rows


def design(ep, source):
    # Strict allowlist. Labels, geometry, seed, phase and instruction are absent from probe inputs.
    proprio = ep["prop"][:, :7]
    if source == "proprio":
        return proprio
    key = source.split("+")[0]
    if key not in ("visual96", "visual256", "random96", "random256"):
        raise ValueError(source)
    if source == key:
        return ep[key]
    if source == key + "+proprio":
        return np.concatenate([ep[key], proprio], axis=1)
    raise ValueError(source)


def train_penalty(x, y, seeds):
    """Robustness check: select ridge regularization within the ten training episodes."""
    penalties = (0.1, 10., 100., 1000., 10000.)
    errors = np.zeros(len(penalties))
    for held in np.unique(seeds):
        keep = seeds != held
        xm, xs = x[keep].mean(0), x[keep].std(0).clip(1e-4)
        xx = ((x[keep] - xm) / xs).astype(np.float64)
        val = (x[~keep] - xm) / xs
        ym = y[keep].mean(0)
        gram, rhs = xx.T @ xx, xx.T @ (y[keep] - ym)
        for i, penalty in enumerate(penalties):
            beta = np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)
            errors[i] += np.linalg.norm(val @ beta + ym - y[~keep], axis=1).mean()
    return penalties[np.argmin(errors)]


def regress(x, y, test, penalty):
    xm, xs = x.mean(0), x.std(0).clip(1e-4)
    ym, ys = y.mean(0), y.std(0).clip(1.)
    x, test = (x - xm) / xs, (test - xm) / xs
    y = (y - ym) / ys
    xd = x.astype(np.float64)
    gram, rhs = xd.T @ xd, xd.T @ y
    out = {}
    for name, alpha in (("ridge", 10.), ("ridge_cv", penalty)):
        ridge = np.linalg.solve(gram + alpha * np.eye(len(gram)), rhs)
        out[name] = (test @ ridge) * ys + ym
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    tx, ty = [torch.from_numpy(a.astype(np.float32)) for a in (x, y)]
    for _ in range(600):
        idx = rng.integers(len(x), size=128)
        loss = (model(tx[idx]) - ty[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        pred = model(torch.from_numpy(test.astype(np.float32))).numpy()
    out["mlp"] = pred * ys + ym
    return out


def run(cache, out):
    episodes = []
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as d:
            episodes.append(dict(d))
    train = [e for e in episodes if e["split"] == "train"]
    dev = [e for e in episodes if e["split"] == "dev"]
    assert len(train) == 10 and len(dev) == 8
    assert len({int(e["seed"][0]) for e in episodes}) == len(episodes)
    y = np.concatenate([e["relative_mm"] for e in train])
    sources = ["proprio"] + [k + suffix for k in ("visual96", "visual256", "random96", "random256")
                             for suffix in ("", "+proprio")]
    rows = []
    for source in sources:
        x = np.concatenate([design(e, source) for e in train])
        test = np.concatenate([design(e, source) for e in episodes])
        penalty = train_penalty(x, y, np.concatenate([e["seed"] for e in train]))
        for name, pred in regress(x, y, test, penalty).items():
            start = 0
            for e in episodes:
                xyz = e["relative_mm"]
                end = start + len(xyz)
                diff = pred[start:end] - xyz
                for group, mask in (("all", np.ones(len(xyz), bool)), ("approach", e["approach"]),
                                    ("reset", np.arange(len(xyz)) == 0)):
                    err = diff[mask]
                    rows.append(dict(source=source, probe=name, seed=int(e["seed"][0]), split=e["split"].item(),
                                     kind=e["kind"].item(), subset=group, ticks=len(err),
                                     penalty=penalty if name == "ridge_cv" else 10 if name == "ridge" else None,
                                     mean_dist_mm=np.linalg.norm(err, axis=1).mean(),
                                     mean_xy_mm=np.linalg.norm(err[:, :2], axis=1).mean(),
                                     z_mae_mm=np.abs(err[:, 2]).mean()))
                start = end
    write_rows(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.cache, a.out)
