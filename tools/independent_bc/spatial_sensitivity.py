"""Offline one-step BC proposal sensitivity with matched cross-episode camera triplets."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from policy.net import BCNet, CHUNK, ACT_DIM, MAX_STEP


@torch.inference_mode()
def proposals(net, visual, prop):
    x = torch.from_numpy(np.concatenate([visual, prop], axis=1))
    raw = net.head(x).view(len(x), CHUNK, ACT_DIM)[:, 0].numpy()
    return raw, np.c_[raw[:, :6].clip(-1, 1) * MAX_STEP, raw[:, 6] >= .5]


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def phase_groups(episode):
    return np.array([str(p).split()[0] for p in episode["phase"]])


def match(recipient, donor):
    """Same task phase, then closest arm posture among ticks in that donor episode."""
    source, target = phase_groups(recipient), phase_groups(donor)
    matches = np.full(len(source), -1, dtype=int)
    for phase in np.unique(source):
        i, j = np.flatnonzero(source == phase), np.flatnonzero(target == phase)
        if len(j):
            diff = recipient["prop"][i, None, :6] - donor["prop"][None, j, :6]
            matches[i] = j[np.argmin(np.square(diff).sum(-1), axis=1)]
    return matches


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 1e-12 else None


def run(cache, weights, out):
    out.mkdir(parents=True, exist_ok=False)
    episodes = []
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as d:
            if d["split"].item() == "dev":
                episodes.append(dict(d))
    assert len(episodes) == 8
    rows, directions = [], []
    for size in (96, 256):
        net = BCNet().eval()
        net.load_state_dict(load_file(str(weights / f"visual-{size}" / "model.safetensors")))
        for e in episodes:
            v = f"visual{size}"
            raw, correct = proposals(net, e[v], e["prop"])
            np.testing.assert_allclose(raw, e[f"raw{size}"], atol=1e-5, rtol=1e-5)
            _, gray = proposals(net, np.repeat(e[f"gray{size}"], len(correct), axis=0), e["prop"])
            seed, kind = int(e["seed"][0]), str(e["kind"])
            for d in episodes:
                other = int(d["seed"][0])
                if d["kind"] != kind or other == seed:
                    continue
                m = match(e, d)
                i = np.flatnonzero(m >= 0)
                _, shuffled = proposals(net, d[v][m[i]], e["prop"][i])
                base = correct[i]
                for condition, pred in (("correct", base), ("shuffle", shuffled), ("gray", gray[i])):
                    for subset, mask in (("all", np.ones(len(i), bool)), ("approach", e["approach"][i])):
                        r, b, truth = pred[mask], base[mask], e["command"][i[mask]]
                        rows.append(dict(width=size, kind=kind, seed=seed, donor=other, condition=condition,
                                         subset=subset, ticks=len(r),
                                         arm_change_mrad=np.abs(r[:, :6] - b[:, :6]).mean()*1000,
                                         arm_mae_mrad=np.abs(r[:, :6] - truth[:, :6]).mean()*1000,
                                         grip_flip=np.mean(r[:, 6] != b[:, 6]),
                                         grip_accuracy=np.mean(r[:, 6] == truth[:, 6])))
                if other < seed:
                    continue
                # Reset isolates scene changes with exactly identical policy proprioception and keyword inputs.
                np.testing.assert_array_equal(e["prop"][0], d["prop"][0])
                np.testing.assert_allclose(e["reset_jac"], d["reset_jac"], atol=1e-12)
                _, swap0 = proposals(net, d[v][:1], e["prop"][:1])
                dx = d["relative_mm"][0, :2] - e["relative_mm"][0, :2]
                dq = swap0[0, :6] - correct[0, :6]
                expert = d["command"][0, :6] - e["command"][0, :6]
                J = e["reset_jac"][:2] * 1000
                directions.append(dict(width=size, kind=kind, seed=seed, donor=other, target_shift_mm=np.linalg.norm(dx),
                                       arm_change_mrad=np.abs(dq).mean()*1000, predicted_xy_shift_mm=np.linalg.norm(J @ dq),
                                       expert_xy_shift_mm=np.linalg.norm(J @ expert), xy_cos=cosine(J @ dq, dx),
                                       expert_xy_cos=cosine(J @ expert, dx), expert_arm_cos=cosine(dq, expert)))
    write_rows(out / "sensitivity.csv", rows)
    write_rows(out / "reset_directions.csv", directions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "weights", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.cache, a.weights, a.out)
