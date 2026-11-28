"""Short H100 LoRA fine-tune on receipt-backed UR12e demonstrations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from peft import LoraConfig, get_peft_model
import torch

from policy.net import CAMS, MAX_STEP
from policy.pi05 import BatchEncoder, CHUNK, SIZE, encode_actions, load_base
from tools.train_bc import chunk_targets


def load_pilot(demos, manifest):
    files = manifest["files"]
    if len(set(files)) != len(files) or any(Path(name).name != name or not name.endswith(".npz") for name in files):
        raise ValueError("pilot requires distinct receipt-backed .npz basenames")
    images = np.empty((manifest["frames"], SIZE, SIZE, 3 * len(CAMS)), dtype=np.uint8)
    props, actions, instructions, episodes = [], [], [], []
    start = offset = 0
    for file in files:
        with np.load(demos / file) as shard:
            frames = shard["imgs"]
            stop = start + len(frames)
            if frames.dtype != np.uint8 or frames.shape != images[start:stop].shape:
                raise ValueError(f"{file}: expected 224×224 packed RGB triplets")
            images[start:stop] = frames
            start = stop
            props.append(shard["props"])
            actions.append(shard["acts"])
            instructions.append(shard["instr"])
            unique, ids = np.unique(shard["eps"], return_inverse=True)
            episodes.append(offset + ids)
            offset += len(unique)
    if start != len(images) or offset != manifest["episodes"] or offset < 2:
        raise ValueError("pilot data does not match the frozen archive counts")
    return images, np.concatenate(props), np.concatenate(actions), np.concatenate(instructions), np.concatenate(episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "manifest", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("steps and batch must be positive")
    started = time.monotonic()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    net = load_base(args.base, train=True)
    target_modules = (r"model\.(?:paligemma_with_expert\.gemma_expert\..*\.(?:q_proj|k_proj|v_proj|o_proj)"
                      r"|action_(?:in|out)_proj)")
    policy = get_peft_model(net, LoraConfig(r=16, lora_alpha=32, target_modules=target_modules))
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, fused=True)
    manifest = json.loads(args.manifest.read_text())
    images, state, actions, instructions, episodes = load_pilot(args.data, manifest)
    episode_ids = np.unique(episodes)
    validation = rng.choice(episode_ids, max(1, len(episode_ids) // 20), replace=False)
    train = np.flatnonzero(~np.isin(episodes, validation))
    val = np.flatnonzero(np.isin(episodes, validation))
    bounds = np.quantile(state[train], (0.01, 0.99), axis=0).tolist()
    encoder = BatchEncoder(args.base, net.config, bounds)
    # chunk_targets zeros padded joint tails and returns joint deltas already divided by MAX_STEP.
    chunks = chunk_targets(actions, episodes)
    if chunks.shape[1] != CHUNK:
        raise ValueError("demonstration and π0.5 action chunks differ")
    chunks[..., :6] *= MAX_STEP
    chunks = encode_actions(chunks)
    print(f"π0.5 LoRA: {len(episode_ids)} demos, {len(images)} frames, "
          f"{sum(p.numel() for p in params):,} trainable parameters", flush=True)

    def loss_at(index):
        batch = encoder.encode(images[index], state[index], instructions[index])
        batch["action"] = torch.from_numpy(chunks[index]).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch)
        return loss

    loop_start = time.monotonic()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_at(rng.choice(train, args.batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"pi05 step {step} loss={loss.item():.4f}", flush=True)
    torch.cuda.synchronize()
    loop_s = time.monotonic() - loop_start
    policy.eval()
    with torch.no_grad():
        val_loss = float(loss_at(rng.choice(val, args.batch)))
    args.out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.out / "adapter", save_embedding_layers=False)
    (args.out / "ur12e.json").write_text(json.dumps({"state_bounds": bounds}, indent=2))
    report = {"episodes": len(episode_ids), "frames": len(images), "steps": args.steps,
              "batch": args.batch, "gpu": torch.cuda.get_device_name(),
              "train_s": time.monotonic() - started, "loop_s": loop_s,
              "train_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "val_loss": val_loss}
    (args.out / "training.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
