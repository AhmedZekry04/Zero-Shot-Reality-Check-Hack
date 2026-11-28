"""Multi-GPU DDP LoRA fine-tuning worker for FLUX 3 Action on UR12e 360x640 demos."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from safetensors import safe_open
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


def patch_natten_flex_compile() -> None:
    import natten
    from lerobot.policies.flux3.f3 import video_vae as _f3_vvae

    natten.allow_flex_compile(True)
    orig_na2d = _f3_vvae.na2d
    orig_na3d = _f3_vvae.na3d

    def _wrap(fn, name):
        seen = set()

        def _inner(*args, **kwargs):
            kwargs.setdefault("backend", "flex-fna")
            kwargs.setdefault("torch_compile", True)
            q = args[0] if args else kwargs.get("query")
            key = (name, tuple(q.shape), str(kwargs.get("kernel_size")), str(kwargs.get("is_causal")))
            t0 = time.monotonic()
            out = fn(*args, **kwargs)
            if key not in seen:
                seen.add(key)
                if int(os.environ.get("RANK", "0")) == 0:
                    torch.cuda.synchronize()
                    print(f"[na] compiled {key} in {time.monotonic() - t0:.2f}s", flush=True)
            return out

        return _inner

    _f3_vvae.na2d = _wrap(orig_na2d, "na2d")
    _f3_vvae.na3d = _wrap(orig_na3d, "na3d")


class Flux3EpisodeDataset(Dataset):
    """Samples (1 + chunk_size)-frame windows from 360x640 JPEG-compressed episode .npz files."""

    def __init__(self, dataset_root: Path, chunk_size: int = 17, n_obs_steps: int = 1):
        self.root = dataset_root
        self.ep_dir = dataset_root / "episodes"
        self.manifest = json.loads((dataset_root / "manifest.json").read_text())
        self.chunk_size = chunk_size
        self.n_obs_steps = n_obs_steps
        self.window_frames = n_obs_steps + chunk_size

        self.episodes = []
        self.index: list[tuple[int, int]] = []
        for ep in self.manifest["episodes"]:
            n = int(ep["length"])
            if n < self.window_frames:
                continue
            ep_idx = len(self.episodes)
            self.episodes.append(ep)
            # Sample every valid starting frame t where [t, t + window_frames) fits in episode
            for t in range(0, n - self.window_frames + 1):
                self.index.append((ep_idx, t))

        self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.index)

    def _load_ep(self, ep_idx: int) -> dict:
        if ep_idx not in self._cache:
            # Keep a small per-worker LRU cache so repeated windows from same episode avoid disk I/O
            if len(self._cache) >= 32:
                self._cache.pop(next(iter(self._cache)))
            p = self.ep_dir / self.episodes[ep_idx]["file"]
            with np.load(p, allow_pickle=True) as d:
                self._cache[ep_idx] = {
                    "wrist_jpg": d["wrist_jpg"].tolist(),
                    "left_jpg": d["left_jpg"].tolist(),
                    "right_jpg": d["right_jpg"].tolist(),
                    "state": d["state"].astype(np.float32),
                    "action": d["action"].astype(np.float32),
                    "q_tgt": d["q_tgt"].astype(np.float32),
                    "instruction": str(d["instruction"]),
                }
        return self._cache[ep_idx]

    @staticmethod
    def _decode_frames(jpg_list: list[bytes], start: int, end: int) -> torch.Tensor:
        frames = []
        for i in range(start, end):
            img = Image.open(io.BytesIO(jpg_list[i])).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)  # (H, W, 3)
            frames.append(torch.from_numpy(arr).permute(2, 0, 1))  # (3, H, W)
        return torch.stack(frames, dim=0)  # (T, 3, H, W) uint8

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self.index[idx]
        ep = self._load_ep(ep_idx)
        end = t + self.window_frames

        wrist = self._decode_frames(ep["wrist_jpg"], t, end)
        left = self._decode_frames(ep["left_jpg"], t, end)
        right = self._decode_frames(ep["right_jpg"], t, end)

        # State history: (n_obs_steps, 7)
        state = torch.from_numpy(ep["state"][t : t + self.n_obs_steps].copy())

        # Absolute command window: (n_obs_steps + chunk_size, 7) = [q_tgt_t, cmd_t, ..., cmd_{t+chunk-1}]
        # Use q_tgt[t] (the actual tracked command entering step t) so step t-1 execution noise
        # does not leak into the first target delta (cmd_t - anchor).
        anchor = ep["q_tgt"][t : t + 1].copy()
        future_cmds = ep["action"][t : t + self.chunk_size].copy()
        cmd_window = torch.from_numpy(np.concatenate([anchor, future_cmds], axis=0))

        return {
            "observation.images.wrist": wrist,
            "observation.images.left": left,
            "observation.images.right": right,
            "observation.state": state,
            "action": cmd_window,
            "task": ep["instruction"],
        }


def load_droid_trunk_into_ur12e(dit: torch.nn.Module, ckpt_path: str, modality: str, head_seed: int = 0) -> None:
    from lerobot.policies.flux3.f3 import wiring

    dtype = next(dit.parameters()).dtype
    sd: dict[str, torch.Tensor] = {}
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        for raw_key in f.keys():
            key = raw_key.removeprefix("dit.")
            if wiring.unused_content_key(key, dit.in_channels):
                continue
            parts = key.split(".")
            if len(parts) >= 3 and parts[0] in wiring.HEAD_KINDS and parts[1].startswith("action_prediction"):
                # Drop Franka 8-dim heads; we initialize fresh 7-dim UR12e heads below
                continue
            if (
                len(parts) >= 3
                and parts[0] in wiring.SHARED_KINDS
                and parts[1] in ("action_prediction_droid", "action_prediction_droid_cond", "action_prediction", "action_prediction_cond")
            ):
                parts[1] = f"{modality}_cond" if parts[1].endswith("_cond") else modality
                key = ".".join(parts)
            sd[key] = f.get_tensor(raw_key)

    expected = dit.state_dict()
    fresh_prefixes = tuple(n + "." for n in wiring.fresh_module_names(modality))
    missing = [k for k in expected.keys() - sd.keys() if not k.startswith(fresh_prefixes)]
    if missing:
        raise ValueError(f"Checkpoint missing non-head keys: {missing[:8]}")
    unexpected = sd.keys() - expected.keys()
    if unexpected:
        raise ValueError(f"Checkpoint has unexpected keys: {sorted(unexpected)[:8]}")

    emb = dit.emb_in[modality].weight
    emb_cond = dit.emb_in[f"{modality}_cond"].weight
    fresh = wiring.fresh_head_state_dict(emb.shape[0], modality, emb.shape[1], head_seed, emb_cond.shape[1])
    for k in expected.keys() - sd.keys():
        sd[k] = fresh[k]

    dit.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True)


def save_merged_checkpoint(
    peft_policy,
    config,
    preprocess,
    postprocess,
    ema_shadow: dict[str, torch.Tensor],
    save_dir: Path,
    lora_r: int,
    lora_alpha: int,
) -> None:
    """Save a standalone merged Flux3Policy (no PEFT runtime dependency) using EMA weights."""
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)
    scaling = lora_alpha / lora_r

    # Build full base state dict from peft_policy.base_model.model with EMA weights substituted
    raw_sd = {k: v.detach().cpu() for k, v in peft_policy.named_parameters()}
    for name, val in ema_shadow.items():
        if name in raw_sd:
            raw_sd[name] = val.detach().cpu()

    # Collect LoRA A/B pairs and modules_to_save
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    modules_to_save: dict[str, torch.Tensor] = {}
    base_weights: dict[str, torch.Tensor] = {}

    for full_name, tensor in raw_sd.items():
        # PEFT prefixes everything with "base_model.model."
        name = full_name.removeprefix("base_model.model.")
        if ".lora_A.default.weight" in name:
            prefix = name.replace(".lora_A.default.weight", "")
            lora_a[prefix] = tensor
        elif ".lora_B.default.weight" in name:
            prefix = name.replace(".lora_B.default.weight", "")
            lora_b[prefix] = tensor
        elif ".modules_to_save.default." in name:
            clean = name.replace(".modules_to_save.default.", ".")
            modules_to_save[clean] = tensor
        elif ".original_module." in name:
            continue
        elif ".base_layer." in name:
            clean = name.replace(".base_layer.", ".")
            base_weights[clean] = tensor
        else:
            base_weights[name] = tensor

    # Also include non-parameter buffers (if any in dit)
    for full_name, buf in peft_policy.named_buffers():
        name = full_name.removeprefix("base_model.model.")
        if ".original_module." in name or ".lora_" in name:
            continue
        name = name.replace(".modules_to_save.default.", ".").replace(".base_layer.", ".")
        if name.startswith("dit.") and name not in base_weights:
            base_weights[name] = buf.detach().cpu()

    # Merge LoRA deltas into base weights
    merged_count = 0
    for prefix, a_w in lora_a.items():
        b_w = lora_b[prefix]
        w_key = f"{prefix}.weight"
        base = base_weights[w_key]
        delta = (b_w.float() @ a_w.float()) * scaling
        base_weights[w_key] = (base.float() + delta).to(base.dtype)
        merged_count += 1

    # Substitute trained modules_to_save (fresh UR12e heads)
    for k, v in modules_to_save.items():
        base_weights[k] = v

    # Keep only dit.* weights (frozen VAE and text encoder live in /weights/video_vae.safetensors and /weights/text_encoder)
    dit_only = {k: v.contiguous() for k, v in base_weights.items() if k.startswith("dit.")}
    save_file(dit_only, str(save_dir / "model.safetensors"))

    # Save clean Flux3Config (use_peft=False, pretrained_path=None) + pre/postprocessors
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else None
    config.use_peft = False
    config.save_pretrained(str(save_dir))
    preprocess.save_pretrained(str(save_dir))
    postprocess.save_pretrained(str(save_dir))
    print(f"[save] Saved merged standalone checkpoint to {save_dir} ({len(dit_only)} tensors, {merged_count} LoRA layers merged)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", default="gd", choices=["gd", "sd", "root"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--chunk-size", type=int, default=17)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--heads-mult", type=float, default=5.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--save-freq", type=int, default=500)
    ap.add_argument("--log-freq", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["F3_NATTEN_BACKEND"] = "flex-fna"

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    patch_natten_flex_compile()

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.flux3.configuration_flux3 import Flux3Config
    from lerobot.policies.flux3.f3.wiring import fresh_module_names
    from lerobot.policies.flux3.modeling_flux3 import Flux3Policy
    from peft import LoraConfig, get_peft_model

    dataset_root = Path("/flux3-cache") / args.dataset
    manifest = json.loads((dataset_root / "manifest.json").read_text())

    if args.variant == "root":
        src_ckpt = "/flux3-cache/flux-3-action-droid/model.safetensors"
        num_steps, g_scale = 4, 4.0
    elif args.variant == "gd":
        src_ckpt = "/flux3-cache/flux-3-action-droid/variants/gd/model.safetensors"
        num_steps, g_scale = 4, 1.0
    else:
        src_ckpt = "/flux3-cache/flux-3-action-droid/variants/sd/model.safetensors"
        num_steps, g_scale = 1, 1.0

    modality = "action_prediction_ur12e"
    config = Flux3Config(
        n_obs_steps=1,
        input_features={
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
            "observation.images.left": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
            "observation.images.right": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
        device="cuda",
        dtype=torch.bfloat16,
        use_amp=False,
        use_peft=False,
        push_to_hub=False,
        conditioning="history",
        condition_on_past_actions=False,
        action_representation="delta",
        delta_absolute_dims=[6],
        history_snapshots=1,
        normalization_stats=manifest["normalization_stats"],
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        fps=20.0,
        camera_layout="droid",
        camera_keys=[
            "observation.images.wrist",
            "observation.images.left",
            "observation.images.right",
        ],
        canvas_hw=(544, 736),
        action_modality=modality,
        action_scale=2.0,
        gripper_flip_dims=[],
        video_vae_id="/flux3-cache/flux-3-action-base/video_vae.safetensors",
        text_encoder_id="/flux3-cache/flux-3-action-base/text_encoder",
        trunk_weights=None,
        sampler="cosmos_unipc",
        num_inference_steps=num_steps,
        guidance_scale=g_scale,
        guidance_scale_action=1.0,
        sampler_shift=5.0,
        gradient_checkpointing=True,
        caption_dropout=0.1,
        augment=False,
        action_loss_weight=1.0,
        video_loss_weight=0.1,
        optimizer_lr=args.lr,
        optimizer_lr_heads_multiplier=args.heads_mult,
    )

    if is_main:
        print(
            f"[train] Building Flux3Policy (variant={args.variant}, chunk={args.chunk_size}, "
            f"world={world_size}, bs={args.batch_size}x{args.grad_accum}x{world_size}={args.batch_size*args.grad_accum*world_size})",
            flush=True,
        )

    policy = Flux3Policy(config, _load_trunk_weights=False)
    load_droid_trunk_into_ur12e(policy.dit, src_ckpt, modality=modality, head_seed=0)
    policy.frozen.video_vae.module.eval().requires_grad_(False)
    policy.frozen.text_encoder.eval().requires_grad_(False)

    # Avoid NATTEN3D flex-fna compilation stall on T=17 (425k tokens) in rc-policy:v13 (which has no
    # compiled NATTEN CUDA kernels): encode each 4-frame stride keyframe via single-frame na2d
    # (exact same (B, 96, 1 + (T-1)//4, H//32, W//32) latent shape; inference only ever uses T=1 na2d).
    _vae = policy.frozen.video_vae
    _orig_encode_task = _vae.encode_task

    def _fast_encode_task(video: torch.Tensor) -> torch.Tensor:
        t = video.shape[2]
        if t == 1:
            return _orig_encode_task(video)
        latents = [_orig_encode_task(video[:, :, i : i + 1]) for i in range(0, t, 4)]
        return torch.cat(latents, dim=2)

    _vae.encode_task = _fast_encode_task

    preprocess, postprocess = make_pre_post_processors(config)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=r".*\.(q_proj|k_proj|v_proj|attn_out|mlp_in|mlp_out)",
        modules_to_save=[f"dit.{n}" for n in fresh_module_names(modality)],
    )
    peft_policy = get_peft_model(policy, lora_cfg)
    peft_policy.to(f"cuda:{local_rank}")

    if is_main:
        trainable = sum(p.numel() for p in peft_policy.parameters() if p.requires_grad)
        total = sum(p.numel() for p in peft_policy.parameters())
        print(f"[train] Trainable params: {trainable/1e6:.2f}M / {total/1e6:.2f}M ({100*trainable/total:.2f}%)", flush=True)

    head_prefixes = tuple(f"dit.{n}." for n in fresh_module_names(modality))
    trunk_params, head_params = [], []
    for name, p in peft_policy.named_parameters():
        if not p.requires_grad:
            continue
        clean = name.removeprefix("base_model.model.")
        if any(clean.startswith(hp) for hp in head_prefixes):
            head_params.append(p)
        else:
            trunk_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.heads_mult},
        ],
        betas=(0.9, 0.999),
        weight_decay=0.0,
        eps=1e-8,
    )
    warmup_steps = min(50, max(1, args.steps // 10))
    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = min(1.0, float(cur_step - warmup_steps) / float(max(1, args.steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    if world_size > 1:
        ddp_policy = DDP(peft_policy, device_ids=[local_rank], find_unused_parameters=True)
    else:
        ddp_policy = peft_policy

    dataset = Flux3EpisodeDataset(dataset_root, chunk_size=args.chunk_size, n_obs_steps=1)
    if is_main:
        print(f"[train] Dataset: {len(dataset.episodes)} episodes, {len(dataset)} windows", flush=True)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    ema_shadow: dict[str, torch.Tensor] = {}
    if is_main and args.ema_decay > 0.0:
        for name, p in peft_policy.named_parameters():
            if p.requires_grad:
                ema_shadow[name] = p.detach().float().clone()

    out_root = Path(args.output_dir)
    if is_main:
        out_root.mkdir(parents=True, exist_ok=True)

    ddp_policy.train()
    epoch = 0
    step = 0
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    t_start = time.monotonic()
    t_log = t_start
    running_loss = 0.0
    running_v = 0.0
    running_a = 0.0
    log_n = 0
    history_log = []

    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for raw_batch in loader:
            batch = preprocess(raw_batch)
            sync_grad = (micro + 1) % args.grad_accum == 0
            ctx = ddp_policy.no_sync() if (world_size > 1 and not sync_grad) else torch.enable_grad()
            with ctx:
                loss, info = ddp_policy(batch)
                (loss / args.grad_accum).backward()

            running_loss += float(loss.detach().item())
            running_v += float(info.get("video_mse", 0.0))
            running_a += float(info.get("action_mse", 0.0))
            log_n += 1
            micro += 1

            if sync_grad:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in peft_policy.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if is_main:
                    if args.ema_decay > 0.0:
                        with torch.no_grad():
                            for name, p in peft_policy.named_parameters():
                                if p.requires_grad:
                                    ema_shadow[name].mul_(args.ema_decay).add_(p.detach().float(), alpha=1.0 - args.ema_decay)

                    if step % args.log_freq == 0 or step == 1:
                        now = time.monotonic()
                        dt = now - t_log
                        t_log = now
                        row = {
                            "step": step,
                            "loss": round(running_loss / max(1, log_n), 5),
                            "video_mse": round(running_v / max(1, log_n), 5),
                            "action_mse": round(running_a / max(1, log_n), 5),
                            "elapsed_s": round(now - t_start, 1),
                            "step_s": round(dt / max(1, args.log_freq if step > 1 else 1), 2),
                            "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        }
                        history_log.append(row)
                        print(
                            f"[step {step:4d}/{args.steps}] loss={row['loss']:.4f} "
                            f"vid={row['video_mse']:.4f} act={row['action_mse']:.4f} "
                            f"({row['step_s']:.2f}s/step, elapsed={row['elapsed_s']:.0f}s, gpu={row['gpu_gb']:.1f}GB)",
                            flush=True,
                        )
                        running_loss = running_v = running_a = 0.0
                        log_n = 0

                    if step % args.save_freq == 0 or step == args.steps:
                        ckpt_dir = out_root / f"step_{step:05d}"
                        save_merged_checkpoint(
                            peft_policy, config, preprocess, postprocess, ema_shadow, ckpt_dir, args.lora_r, args.lora_alpha
                        )
                        (out_root / "train_log.json").write_text(json.dumps(history_log, indent=2))

                if step >= args.steps:
                    break

    if is_main:
        final_dir = out_root / "final"
        save_merged_checkpoint(
            peft_policy, config, preprocess, postprocess, ema_shadow, final_dir, args.lora_r, args.lora_alpha
        )
        summary = {
            "variant": args.variant,
            "dataset": args.dataset,
            "episodes": len(dataset.episodes),
            "windows": len(dataset),
            "steps": args.steps,
            "world_size": world_size,
            "effective_batch_size": args.batch_size * args.grad_accum * world_size,
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "final_metrics": history_log[-1] if history_log else {},
            "output_dir": str(final_dir),
        }
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[train] DONE: {json.dumps(summary)}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
