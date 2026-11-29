"""Full π0.5 fine-tune on a 224×224 episode cache with current and goal views (torchrun, DDP + ZeRO-1)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.distributed as dist

CAMS = ("wrist", "left", "right")
CHUNK = 16
SIZE = 224
MAX_STEP = 0.05
GOAL_KEYS = tuple(f"observation.images.goal_{cam}" for cam in CAMS)
HEAVY = ("_then_", "washer_on_bolt", "bore_m30", "hex_m30", "m16b_bore")
WEAK = ("m24n_hex_m24", "nut_bolt_then_tray", "small_bolt_then_nut")
POSE_WEIGHT = {"leaning": 2.0, "standing": 1.5, "on_edge": 1.5}


def square(image):
    return ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR)


def npy_offsets(path, names):
    """Absolute file offsets of uncompressed .npy payloads inside an np.savez archive."""
    out = {}
    with open(path, "rb") as f, zipfile.ZipFile(f) as box:
        for name in names:
            info = box.getinfo(name + ".npy")
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path}:{name} is compressed")
            f.seek(info.header_offset)
            local = f.read(30)
            f.seek(info.header_offset + 30 + int.from_bytes(local[26:28], "little")
                   + int.from_bytes(local[28:30], "little"))
            major, _ = np.lib.format.read_magic(f)
            (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(f)
            out[name] = f.tell()
    return out


def load_episode(path):
    with np.load(path) as z:
        row = {k: z[k] for k in ("observation_state", "action_clean_delta", "task_index",
                                 *(f"off_{c}" for c in CAMS))}
    row["base"] = npy_offsets(path, [f"jpeg_{c}" for c in CAMS])
    return row


def encode_actions(actions):
    scaled = actions.astype(np.float32).copy()
    scaled[..., :6] /= MAX_STEP
    scaled[..., 6] = 2 * scaled[..., 6] - 1
    return scaled


class Frames(torch.utils.data.Dataset):
    """One sample = current views, goal views, 7-d state tokens and a 16-step clean_delta chunk."""

    def __init__(self, cache, episodes, goals, tasks, bounds, tokenizer_path, cap, use_goals, augment):
        self.cache, self.goals, self.tasks, self.cap = cache, goals, tasks, cap
        self.use_goals, self.augment = use_goals, augment
        self.low, self.high = np.asarray(bounds, dtype=np.float32)
        self.tokenizer_path, self.tokenizer = tokenizer_path, None
        self.paths = [f"{cache}/ep/{e:05d}.npz" for e in episodes["ids"]]
        for key in ("state", "clean", "start", "length", "episode", "jpeg_pos", "jpeg_len", "task", "goal_row"):
            setattr(self, key, episodes[key])

    def __len__(self):
        return len(self.state)

    def _jitter(self, rng, image):
        if not self.augment or rng.random() > 0.8:
            return image
        out = image.astype(np.float32)
        out = (out - out.mean()) * rng.uniform(0.9, 1.1) + out.mean() * rng.uniform(0.9, 1.1)
        dx, dy = rng.integers(-6, 7, size=2)
        out = np.roll(out, (dy, dx), axis=(0, 1))
        return np.clip(out, 0, 255).astype(np.uint8)

    def __getitem__(self, i):
        if self.tokenizer is None:
            from sentencepiece import SentencePieceProcessor
            self.tokenizer = SentencePieceProcessor(model_file=self.tokenizer_path)
        rng = np.random.default_rng()
        ep, start, length = self.episode[i], self.start[i], self.length[i]
        t = i - start
        views = []
        with open(self.paths[ep], "rb") as f:
            for c in range(len(CAMS)):
                f.seek(int(self.jpeg_pos[i, c]))
                with Image.open(BytesIO(f.read(int(self.jpeg_len[i, c])))) as image:
                    views.append(self._jitter(rng, np.asarray(image.convert("RGB"))))
        if self.use_goals:
            views += [self._jitter(rng, g) for g in self.goals[self.goal_row[ep]]]
        stop = min(t + CHUNK, length)
        chunk = np.zeros((CHUNK, 7), dtype=np.float32)
        chunk[:stop - t] = self.clean[i:i + stop - t]
        chunk[stop - t:, 6] = self.clean[start + length - 1, 6]
        state = self.state[i]
        scaled = np.clip((state - self.low) / np.maximum(self.high - self.low, 1e-6), 0, 1)
        bins = np.minimum((scaled * 256).astype(np.int32), 255)
        text = " ".join(self.tasks[self.task[i]].replace("_", " ").split())
        tokens = self.tokenizer.encode(f"Task: {text}, State: {' '.join(map(str, bins))};\nAction: ",
                                       add_bos=True)[:self.cap]
        ids = np.zeros(self.cap, dtype=np.int64)
        ids[:len(tokens)] = tokens
        return (torch.from_numpy(np.stack(views)), torch.from_numpy(ids), len(tokens),
                torch.from_numpy(encode_actions(chunk)))


def index_cache(cache, goals_dir, limit=0, workers=48):
    import pyarrow.parquet as pq
    variant_of, goal_rows, goal_arrays = {}, {}, []
    for path in sorted(Path(goals_dir).glob("*.npz")):
        with np.load(path) as z:
            for e in z["episode_index"]:
                variant_of[int(e)] = path.stem.split("__")[0]
                goal_rows[int(e)] = len(goal_rows)
            goal_arrays.append(z["goals"])
    raw = np.concatenate(goal_arrays)
    goals = np.empty((len(raw), len(CAMS), SIZE, SIZE, 3), dtype=np.uint8)
    for row in range(len(raw)):
        for c in range(len(CAMS)):
            goals[row, c] = np.asarray(square(Image.fromarray(raw[row, :, :, 3 * c:3 * c + 3])))
    ids = sorted(variant_of)
    if limit:
        ids = ids[::max(1, len(ids) // limit)][:limit]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(load_episode, [f"{cache}/ep/{e:05d}.npz" for e in ids]))
    lengths = np.array([len(r["observation_state"]) for r in rows])
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    pos = np.concatenate([np.stack([r["base"][f"jpeg_{c}"] + r[f"off_{c}"][:-1] for c in CAMS], 1) for r in rows])
    size = np.concatenate([np.stack([np.diff(r[f"off_{c}"]) for c in CAMS], 1) for r in rows])
    if Path(cache, "tasks.json").is_file():
        tasks = dict(enumerate(json.loads(Path(cache, "tasks.json").read_text())))
    else:
        tasks_table = pq.read_table(f"{cache}/../merged/meta/tasks.parquet").to_pandas()
        tasks = {int(v): k for k, v in zip(tasks_table.index, tasks_table["task_index"])} \
            if "task_index" in tasks_table else dict(enumerate(tasks_table.index))
    poses = json.loads(Path(cache, "poses.json").read_text()) if Path(cache, "poses.json").is_file() else {}
    pose_factor = np.array([max([POSE_WEIGHT.get(p.split(":")[1], 1.0) for p in poses.get(str(e), [])] or [1.0])
                            for e in ids])
    return {
        "ids": ids, "variant": [variant_of[e] for e in ids], "pose_factor": pose_factor, "goal_row": np.array([goal_rows[e] for e in ids]),
        "state": np.concatenate([r["observation_state"] for r in rows]).astype(np.float32),
        "clean": np.concatenate([r["action_clean_delta"] for r in rows]).astype(np.float32),
        "task": np.concatenate([r["task_index"] for r in rows]).astype(np.int64),
        "episode": np.repeat(np.arange(len(ids)), lengths), "start": np.repeat(starts, lengths),
        "length": np.repeat(lengths, lengths), "jpeg_pos": pos, "jpeg_len": size,
    }, goals, tasks


def frame_weights(index, split):
    variant = np.array(index["variant"])[index["episode"]]
    w = np.where(np.isin(index["episode"], split), 1.0, 0.0)
    for name in set(index["variant"]):
        mask = (variant == name) & (w > 0)
        if mask.any():
            share = 2.0 if any(h in name for h in WEAK) else 1.5 if any(h in name for h in HEAVY) else 1.0
            pose = index["pose_factor"][index["episode"][mask]]
            w[mask] = share * pose / pose.sum()
    return w / w.sum()


def load_model(base, use_goals, dtype, freeze_vision, grad_ckpt=True):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.utils.constants import ACTION
    from safetensors.torch import load_file

    config = PI05Config.from_pretrained(base, local_files_only=True, cli_overrides=["--device=cpu"])
    config.dtype = dtype
    config.chunk_size = config.n_action_steps = CHUNK
    config.gradient_checkpointing = bool(grad_ckpt)
    config.freeze_vision_encoder = bool(freeze_vision)
    if use_goals:
        config.input_features.update({k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, SIZE, SIZE))
                                      for k in GOAL_KEYS})
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    net = PI05Policy(config)
    weights = load_file(Path(base) / "model.safetensors")
    net.load_state_dict(net._convert_openpi_state_dict(weights), strict=True)
    del weights
    return net, config


def to_batch(keys, images, ids, lengths, device):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    images = images.to(device, non_blocking=True).permute(1, 0, 4, 2, 3).float().div_(255)
    batch = dict(zip(keys, images, strict=True))
    batch[OBS_LANGUAGE_TOKENS] = ids.to(device, non_blocking=True)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = (torch.arange(ids.shape[1], device=device)[None]
                                          < lengths.to(device)[:, None])
    return batch


def save(net, config, out, bounds, args, step, *, resume):
    from safetensors.torch import save_file
    target = Path(out) / f"step-{step:06d}"
    target.mkdir(parents=True, exist_ok=True)
    state = net.state_dict()
    save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in state.items()},
              target / "model.safetensors")
    config.save_pretrained(target)
    import shutil
    shutil.copy2(Path(args.base) / "paligemma_tokenizer.model", target / "paligemma_tokenizer.model")
    (target / "ur12e.json").write_text(json.dumps({"state_bounds": bounds, "cams": CAMS, "goals": args.goals,
                                                   "chunk": CHUNK, "step": step}, indent=2))
    if resume:
        save_file({k: v.detach().float().contiguous().cpu().clone() for k, v in state.items()},
                  Path(out) / "resume.safetensors")
        (Path(out) / "resume.json").write_text(json.dumps({"step": step}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--goals-dir", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=32, help="per GPU")
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--goals", type=int, default=1)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--freeze-vision", type=int, default=0)
    p.add_argument("--grad-ckpt", type=int, default=1)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--limit-episodes", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0)
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    started = time.monotonic()
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    index, goals, tasks = index_cache(args.cache, args.goals_dir, args.limit_episodes)
    episodes = np.arange(len(index["ids"]))
    holdout = np.random.default_rng(0).permutation(episodes)[:max(2, len(episodes) // 50)]
    train_eps = np.setdiff1d(episodes, holdout)
    train_frames = np.isin(index["episode"], train_eps)
    bounds = np.quantile(index["state"][train_frames][::7], (0.01, 0.99), axis=0).tolist()
    log(f"index: {len(episodes)} episodes, {train_frames.sum()} train frames, {len(holdout)} held out, "
        f"{time.monotonic() - started:.0f}s")

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    net, config = load_model(args.base, args.goals, dtype, args.freeze_vision, args.grad_ckpt)
    resume = Path(args.out) / "resume.safetensors"
    first = 1
    if resume.exists():
        from safetensors.torch import load_file
        net.load_state_dict(load_file(resume), strict=True)
        first = json.loads((Path(args.out) / "resume.json").read_text())["step"] + 1
        log(f"resumed at step {first}")
    net.to(device).train()
    keys = list(config.image_features)
    tokenizer = str(Path(args.base) / "paligemma_tokenizer.model")
    data = Frames(args.cache, index, goals, tasks, bounds, tokenizer, config.tokenizer_max_length,
                  args.goals, augment=True)
    gen = torch.Generator().manual_seed(1000 * rank + first)
    sampler = torch.utils.data.WeightedRandomSampler(frame_weights(index, train_eps), 10**9, generator=gen)
    loader = iter(torch.utils.data.DataLoader(data, batch_size=args.batch, sampler=sampler,
                                              num_workers=args.workers, pin_memory=True, prefetch_factor=4,
                                              persistent_workers=True, drop_last=True))
    held = np.flatnonzero(np.isin(index["episode"], holdout))
    held = np.random.default_rng(1).choice(held, min(len(held), 4 * args.batch), replace=False)
    eval_set = Frames(args.cache, index, goals, tasks, bounds, tokenizer, config.tokenizer_max_length,
                      args.goals, augment=False)

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local], static_graph=True)
    params = [q for q in net.parameters() if q.requires_grad]
    from torch.distributed.optim import ZeroRedundancyOptimizer
    opt = ZeroRedundancyOptimizer(params, optimizer_class=torch.optim.AdamW, lr=args.lr, betas=(0.9, 0.95),
                                  eps=1e-8, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    log(f"model: {sum(q.numel() for q in params):,} trainable, dtype {args.dtype}, goals {args.goals}, "
        f"world {world}, global batch {world * args.batch}, ready {time.monotonic() - started:.0f}s")

    def evaluate():
        net.eval()
        losses, errors = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(held), args.batch):
                rows = [eval_set[int(i)] for i in held[s:s + args.batch]]
                images, ids, lengths, actions = (torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows]),
                                                 torch.tensor([r[2] for r in rows]), torch.stack([r[3] for r in rows]))
                batch = to_batch(keys, images, ids, lengths, device)
                torch.manual_seed(s)
                batch["action"] = actions.to(device)
                losses.append(float(net(batch)[0]))
                del batch["action"]
                noise = torch.randn((len(rows), CHUNK, config.max_action_dim), device=device,
                                    generator=torch.Generator(device=device).manual_seed(s))
                pred = net.predict_action_chunk(batch, noise=noise)[..., :7].float().cpu()
                errors.append((pred - actions).abs().mean(dim=(0, 1)).numpy())
        net.train()
        err = np.mean(errors, axis=0)
        return float(np.mean(losses)), float(err[:6].mean() * MAX_STEP), float(err[6] / 2)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    metrics = open(Path(args.out) / "metrics.jsonl", "a") if rank == 0 else None
    tick, seen = time.monotonic(), 0
    for step in range(first, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        images, ids, lengths, actions = next(loader)
        batch = to_batch(keys, images, ids, lengths, device)
        batch["action"] = actions.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = ddp(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        seen += args.batch * world
        if step % 25 == 0 or step == first:
            torch.cuda.synchronize()
            elapsed = time.monotonic() - tick
            row = {"step": step, "loss": float(loss), "grad_norm": float(norm), "lr": lr_at(step),
                   "samples_s": seen / elapsed, "mem_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "minutes": (time.monotonic() - started) / 60}
            log(json.dumps(row))
            if metrics:
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
            tick, seen = time.monotonic(), 0
        stop = args.max_minutes and (time.monotonic() - started) / 60 > args.max_minutes
        if step % args.eval_every == 0 or step == args.steps or stop:
            if rank == 0:
                val, joint, grip = evaluate()
                row = {"step": step, "val_loss": val, "val_joint_mae_rad": joint, "val_grip_mae": grip}
                log(json.dumps(row))
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
            dist.barrier()
        if step % args.save_every == 0 or step == args.steps or stop:
            if rank == 0:
                save(net, config, args.out, bounds, args, step, resume=True)
                log(f"saved step {step}")
            dist.barrier()
        if stop:
            break
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
