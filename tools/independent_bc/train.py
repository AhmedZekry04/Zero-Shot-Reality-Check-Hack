"""Matched visual and privileged BC diagnostics on exact-replayed synthetic episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from policy.net import ACT_DIM, BCNet, CHUNK, MAX_STEP, make_prop
from tools.train_bc import chunk_targets, schedule


class PrivilegedNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.head = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                  nn.Linear(256, CHUNK * ACT_DIM))

    def forward(self, x):
        return self.head((x - self.mean) / self.scale).reshape(-1, CHUNK, ACT_DIM)


def features(state, geometry, instruction):
    prop = make_prop(state[:6], state[6], instruction)
    return prop, np.r_[prop, state[7:], geometry]


def load(paths, kind, label, device):
    inputs, targets, seeds = [], [], []
    for path in paths:
        with np.load(path) as d:
            ep = d["eps"]
            if not len(ep) or len(set(ep)) != 1 or int(ep[0]) in seeds:
                raise ValueError(f"{path}: expected a distinct single episode")
            seeds.append(int(ep[0]))
            command = d["command"]
            if label == "measured":
                command[:, :6] = d["measured"]
            n = int(d["sample_rows"]) if "sample_rows" in d else len(ep)
            if not 0 < n <= len(ep):
                raise ValueError(f"{path}: invalid number of supervised observations")
            if "sample_rows" in d and len(ep) < n + CHUNK - 1:
                raise ValueError(f"{path}: recovery window is missing follow-on chunk targets")
            targets.append(chunk_targets(command, ep)[:n])
            prop, privileged = zip(*(features(*row) for row in zip(d["states"][:n], d["poses"][:n], d["instr"][:n], strict=True)))
            inputs.append((d["imgs"][:n], np.asarray(prop, np.float32)) if kind == "visual"
                          else (np.asarray(privileged, np.float32),))
    x = [torch.from_numpy(np.concatenate(col)).to(device) for col in zip(*inputs, strict=True)]
    return x, torch.from_numpy(np.concatenate(targets)).to(device), seeds


def predict(model, x, idx):
    if len(x) == 2:
        return model(x[0][idx].permute(0, 3, 1, 2).float() / 255, x[1][idx])
    return model(x[0][idx])


@torch.no_grad()
def metrics(model, x, y):
    idx = torch.arange(len(y), device=y.device)
    out = torch.cat([predict(model, x, ix) for ix in idx.split(32)])
    # First action at each pre-action observation, without chunk padding or future steps.
    arm_error = (out[:, 0, :6].clamp(-1, 1) - y[:, 0, :6]) * MAX_STEP
    return dict(rows=len(y), arm_mae_mrad=1000 * arm_error.abs().mean().item(),
                arm_rmse_mrad=1000 * arm_error.square().mean().sqrt().item(),
                grip_accuracy=((out[:, 0, 6] >= .5) == y[:, 0, 6].bool()).float().mean().item())


def train(paths, validation, out, kind, label, steps, batch, auxiliary=()):
    if auxiliary and (kind != "privileged" or label != "command"):
        raise ValueError("approach correction windows contain privileged states and exact command labels only")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    command_spaces = set()
    for path in [*paths, *validation, *auxiliary]:
        with np.load(path) as d:
            command_spaces.add(str(d["command_space"]) if "command_space" in d else "submitted")
    if len(command_spaces) != 1:
        raise ValueError("inconsistent command label semantics across the split")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, seeds = load(paths, kind, label, device)
    xv, yv, held = load(validation, kind, label, device)
    if kind == "visual":
        size = tuple(x[0].shape[1:3])
        if size not in ((54, 96), (144, 256)) or tuple(xv[0].shape[1:3]) != size:
            raise ValueError("training and validation need the same supported serving resolution")
    if set(seeds) & set(held):
        raise ValueError("training and held-out seeds overlap")
    if kind == "visual":
        net = BCNet()
    else:
        net = PrivilegedNet(x[0].shape[1])
        net.mean.copy_(x[0].mean(0))
        net.scale.copy_(x[0].std(0, unbiased=False).clamp_min(.02))
    net.to(device)
    base_count = len(y)
    if auxiliary:
        xa, ya, aux_seeds = load(auxiliary, kind, label, device)
        if not set(aux_seeds).issubset(seeds) or batch < 4:
            raise ValueError("recovery windows must use training seeds and a batch of at least four")
        x = [torch.cat([a, b]) for a, b in zip(x, xa, strict=True)]
        y = torch.cat([y, ya])
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    sched = schedule(opt, steps)
    extra = batch // 4 if auxiliary else 0
    for _ in range(steps):
        idx = rng.integers(base_count, size=batch - extra)
        if extra:
            idx = np.r_[idx, rng.integers(base_count, len(y), size=extra)]
        idx = torch.as_tensor(idx, device=device)
        pred = predict(net, x, idx)
        loss = (F.smooth_l1_loss(pred[..., :6], y[idx, :, :6], beta=.1)
                + .5 * F.binary_cross_entropy_with_logits(pred[..., 6] * 4 - 2, y[idx, :, 6]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
    net.eval()
    cfg = dict(arch="bc" if kind == "visual" else "diagnostic_privileged", label=label, exec_steps=4,
               steps=steps, batch=batch, seed=0, train_seeds=seeds, heldout_seeds=held,
               command_space=command_spaces.pop(), safety_guard=True, flange_speed_cap=.5,
               train=metrics(net, [v[:base_count] for v in x], y[:base_count]), heldout=metrics(net, xv, yv))
    if auxiliary:
        cfg.update(auxiliary_seeds=aux_seeds, auxiliary_rows=len(y)-base_count, auxiliary_per_batch=extra)
    if kind == "visual":
        cfg["bc_image_size"] = [x[0].shape[2], x[0].shape[1]]
    out.mkdir(parents=True, exist_ok=False)
    save_file({k: t.detach().cpu().contiguous() for k, t in net.state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps(cfg), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--heldout", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", choices=["visual", "privileged"], required=True)
    p.add_argument("--label", choices=["command", "measured"], default="command")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--auxiliary", type=Path, nargs="+", default=[], help="paired recovery or control windows")
    a = p.parse_args()
    train(a.train, a.heldout, a.out, a.kind, a.label, a.steps, a.batch, a.auxiliary)
