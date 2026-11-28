"""Train the BC policy from local simulated and real LeRobot v3 datasets."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from policy.net import BCNet, CAMS, CHUNK, HOME_Q, IMG_H, IMG_W, MAX_STEP, instruction_features
from tools.train_augment import augment_rgb, measured_delta


def action_chunks(action, state, episodes, *, clean_delta=None):
    deltas = measured_delta(action, state) if clean_delta is None else clean_delta.copy()
    deltas[:, :6] /= MAX_STEP
    frames = np.arange(len(episodes))
    ends = np.r_[np.flatnonzero(episodes[1:] != episodes[:-1]), len(episodes) - 1]
    last = ends[np.searchsorted(ends, frames)]
    targets = np.zeros((len(frames), CHUNK, 7), dtype=np.float32)
    for k in range(CHUNK):
        valid = frames + k <= last
        targets[valid, k] = deltas[frames[valid] + k]
        targets[~valid, k, 6] = deltas[last[~valid], 6]
    return targets


def split_episodes(episodes, rng):
    ids = np.unique(episodes)
    if len(ids) < 2:
        return np.arange(len(episodes)), np.empty(0, dtype=int)
    held_out = rng.choice(ids, max(1, len(ids) // 20), replace=False)
    mask = np.isin(episodes, held_out)
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def mixed_indices(sim, real, size, real_fraction, rng):
    count = int(round(size * real_fraction))
    if not 0.10 <= count / size <= 0.20:
        raise ValueError("batch is too small to allocate the requested 10–20% real samples")
    picks = [(0, int(i)) for i in rng.choice(sim, size - count)]
    picks.extend((1, int(i)) for i in rng.choice(real, count))
    rng.shuffle(picks)
    return picks


class Source:
    def __init__(self, root, repo_id, rng, *, prefer_clean=False):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if not (root / "meta/info.json").is_file():
            raise FileNotFoundError(f"missing local LeRobot metadata: {root}")
        self.dataset = LeRobotDataset(repo_id, root=root, video_backend="pyav", return_uint8=True)
        if self.dataset.fps != 20:
            raise ValueError(f"expected 20 Hz data: {root}")
        cols = ["observation.state", "action", "episode_index"]
        if prefer_clean and "action.clean_delta" in self.dataset.features:
            cols.append("action.clean_delta")
        rows = self.dataset.hf_dataset.select_columns(cols).with_format("numpy")[:]
        self.states = rows["observation.state"]
        self.targets = action_chunks(rows["action"], self.states, rows["episode_index"],
                                     clean_delta=rows.get("action.clean_delta"))
        self.train, self.valid = split_episodes(rows["episode_index"], rng)

    def sample(self, i, augment, rng):
        item = self.dataset[i]
        views = []
        for cam in CAMS:
            rgb = item[f"observation.images.{cam}"].permute(1, 2, 0).numpy()
            if augment:
                rgb = augment_rgb(rgb, rng)
            image = Image.fromarray(rgb).resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
            views.append(np.asarray(image))
        state = self.states[i]
        prop = np.r_[state[:6] - HOME_Q, state[6], instruction_features(item["task"])].astype(np.float32)
        return np.concatenate(views, axis=-1), prop, self.targets[i]


def batch(sources, indices, augment, rng, device):
    images, props, targets = map(np.stack, zip(*(sources[s].sample(i, augment, rng) for s, i in indices)))
    im = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    return im, torch.from_numpy(props).to(device), torch.from_numpy(targets).to(device)


@torch.no_grad()
def validate(net, sources, rng, device):
    net.eval()
    for i, source in enumerate(sources):
        if not len(source.valid):
            continue
        picks = source.valid[np.linspace(0, len(source.valid) - 1, min(256, len(source.valid)), dtype=int)]
        err, grip = 0.0, 0.0
        for idx in np.array_split(picks, max(1, (len(picks) + 31) // 32)):
            im, prop, target = batch(sources, [(i, j) for j in idx], False, rng, device)
            pred = net(im, prop)
            err += (pred[..., :6] - target[..., :6]).abs().mean().item() * len(idx)
            grip += ((pred[..., 6] >= 0.5) == (target[..., 6] >= 0.5)).float().mean().item() * len(idx)
        print(f"val {'real' if i else 'sim'}: joint MAE {err / len(picks) * MAX_STEP * 1000:.2f} mrad/step, "
              f"gripper accuracy {grip / len(picks):.3f}", flush=True)
    net.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="local simulated LeRobot v3 dataset")
    parser.add_argument("--real-data", type=Path, default=Path.home() / "data" / "reality-check-dataset-v3.0",
                        help="local real LeRobot v3 dataset (default: %(default)s)")
    parser.add_argument("--real-fraction", type=float, default=0.15)
    parser.add_argument("--sim-action", choices=("clean", "measured"), default="clean",
                        help="prefer clean commands when present, or force legacy measured labels")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (0.10 <= args.real_fraction <= 0.20 and args.steps > 0 and args.batch > 0
            and 1 <= args.exec_steps <= CHUNK):
        parser.error("expected 10–20% real, positive steps and batch, and 1–16 execution steps")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    sources = (Source(args.data, "training/sim", rng, prefer_clean=args.sim_action == "clean"),
               Source(args.real_data, "w3joe/reality-check-dataset", rng))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = BCNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for step in range(1, args.steps + 1):
        idx = mixed_indices(sources[0].train, sources[1].train, args.batch, args.real_fraction, rng)
        if step == 1:
            print(f"train batch: {sum(s == 0 for s, _ in idx)} sim, {sum(s == 1 for s, _ in idx)} real "
                  f"({device})", flush=True)
        im, prop, target = batch(sources, idx, True, rng, device)
        pred = net(im, prop)
        loss = F.smooth_l1_loss(pred[..., :6], target[..., :6], beta=0.1)
        loss += 0.5 * F.binary_cross_entropy_with_logits(pred[..., 6] * 4.0 - 2.0, target[..., 6])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0 or step == args.steps:
            print(f"step {step}: loss {loss.item():.4f}", flush=True)
            validate(net, sources, rng, device)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
              str(args.out / "model.safetensors"))
    (args.out / "config.json").write_text(json.dumps({"arch": "BCNet", "chunk": CHUNK,
                                                     "exec_steps": args.exec_steps,
                                                     "real_fraction": round(args.real_fraction * args.batch) /
                                                     args.batch}, indent=2) + "\n")
    print(f"saved model.safetensors and config.json to {args.out}", flush=True)


if __name__ == "__main__":
    main()
