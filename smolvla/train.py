"""Fine-tune the pretrained SmolVLA expert on seven-dimensional UR12e actions."""

import argparse
import json
import random
import shutil
import time
from functools import partial
from pathlib import Path

import torch
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from smolvla.data import FPS, LIVE_KEYS, REPO_ID, SIZE
from smolvla.policy import state_with_tracking_error
from smolvla.real_data import CAMERA_KEYS as REAL_CAMERAS, REPO_ID as REAL_REPO

CHUNK = 16
MODEL_IMAGE_SIZE = 256


def collate(samples, camera_keys=LIVE_KEYS, action_key="action", tracking_error_input=False):
    from torch.utils.data import default_collate

    batch = default_collate([
        {**{key: sample[key] for key in ("task", "observation.state")},
         "action": sample[action_key], "action_is_pad": sample[f"{action_key}_is_pad"],
         **{name: sample[key] for name, key in zip(LIVE_KEYS, camera_keys, strict=True)}}
        for sample in samples
    ])
    if tracking_error_input:
        targets = default_collate([sample["target_before"] for sample in samples])
        batch["observation.state"] = state_with_tracking_error(batch["observation.state"], targets)
    return batch


def query_indices(episodes, prefix):
    return [i for ep in episodes for i in range(ep["dataset_from_index"], ep["dataset_to_index"], prefix)]


def phase_query_weights(episodes, prefix, gripper):
    phases = []
    for episode in episodes:
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        close = next((i for i in range(start, end) if gripper[i] < 0.5), end)
        release = next((i for i in range(end - 1, close, -1)
                        if gripper[i] >= 0.5 > gripper[i - 1]), end)
        for i in range(start, end, prefix):
            phases.append(3 if release < end and i + CHUNK > release
                          else 0 if i + CHUNK <= close or close == end
                          else 1 if i < close + CHUNK else 2)
    phases = torch.tensor(phases, dtype=torch.long)
    counts = phases.bincount(minlength=4)
    return counts[phases].double().rsqrt(), counts.tolist()


def save_weights(policy, preprocess, postprocess, base, weights):
    vlm_path = policy.config.vlm_model_name
    try:
        policy.config.vlm_model_name = "vlm"
        policy.save_pretrained(weights)
    finally:
        policy.config.vlm_model_name = vlm_path
    preprocess.save_pretrained(weights, config_filename="policy_preprocessor.json")
    postprocess.save_pretrained(weights, config_filename="policy_postprocessor.json")
    processor_path = weights / "policy_preprocessor.json"
    processor_config = json.loads(processor_path.read_text())
    for processor in processor_config["steps"]:
        if processor.get("registry_name") == "tokenizer_processor":
            processor["config"]["tokenizer_name"] = "vlm"
    processor_path.write_text(json.dumps(processor_config, indent=2) + "\n")
    shutil.copytree(base / "vlm", weights / "vlm",
                    ignore=shutil.ignore_patterns(".cache", "model.safetensors"))


def train(data: Path, base: Path, output: Path, steps: int, batch: int, workers: int,
          learning_rate: float, max_seconds: int, seed: int, checkpoint_every: int = 0,
          feedback_prefix: int = 0, tracking_error_input: bool = False, phase_balanced: bool = False) -> dict:
    if steps < 1 or batch < 1 or workers < 0 or max_seconds < 1 or learning_rate <= 0 or checkpoint_every < 0:
        raise ValueError("invalid training hyperparameters")
    started = time.monotonic()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    output.mkdir(parents=True, exist_ok=False)
    real = (data / "real_conversion.json").is_file()
    if not 0 <= feedback_prefix <= CHUNK or (feedback_prefix and real):
        raise ValueError("invalid training feedback prefix")
    if tracking_error_input and not feedback_prefix:
        raise ValueError("tracking error input requires feedback-aligned demonstrations")
    if phase_balanced and not feedback_prefix:
        raise ValueError("phase-balanced sampling requires feedback-aligned demonstrations")
    action_key = "adapter_intent" if feedback_prefix else "action"
    camera_keys = REAL_CAMERAS if real else LIVE_KEYS
    dataset = LeRobotDataset(
        REAL_REPO if real else REPO_ID, root=data, video_backend="pyav", return_uint8=True,
        delta_timestamps={action_key: [offset / FPS for offset in range(CHUNK)]},
    )
    queries = query_indices(dataset.meta.episodes, feedback_prefix) if feedback_prefix else None
    samples = Subset(dataset, queries) if queries is not None else dataset
    sampler = phase_counts = None
    if phase_balanced:
        actions = dataset.hf_dataset.select_columns([action_key]).with_format(None)[:][action_key]
        weights, phase_counts = phase_query_weights(dataset.meta.episodes, feedback_prefix,
                                                    [action[6] for action in actions])
        sampler = WeightedRandomSampler(weights, len(samples), replacement=True)
    loader = DataLoader(samples, batch_size=batch, shuffle=sampler is None, sampler=sampler, num_workers=workers,
                        pin_memory=True, persistent_workers=workers > 0,
                        collate_fn=partial(collate, camera_keys=camera_keys, action_key=action_key,
                                           tracking_error_input=tracking_error_input))
    config = PreTrainedConfig.from_pretrained(base, local_files_only=True)
    config.device = "cuda"
    config.vlm_model_name = str(base / "vlm")
    config.load_vlm_weights = False
    config.chunk_size = config.n_action_steps = CHUNK
    config.resize_imgs_with_padding = (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)
    config.freeze_vision_encoder = config.train_expert_only = True
    config.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (13 if tracking_error_input else 7,)),
        **{key: PolicyFeature(FeatureType.VISUAL, (3, 360, 640) if real else (3, SIZE, SIZE))
           for key in LIVE_KEYS},
    }
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (7,))}
    stats = {"observation.state": dataset.meta.stats["observation.state"], "action": dataset.meta.stats[action_key]}
    if tracking_error_input:
        rows = dataset.hf_dataset.select_columns(["observation.state", "target_before"]).select(queries).with_format(None)[:]
        states = state_with_tracking_error(torch.tensor(rows["observation.state"], dtype=torch.float32),
                                           rows["target_before"])
        error_stats = get_feature_stats(states[:, 7:].numpy(), axis=0, keepdims=False)
        stats["observation.state"] = {
            key: torch.cat((torch.as_tensor(values), torch.as_tensor(error_stats[key]))).numpy()
            if key in error_stats and key != "count" else values
            for key, values in stats["observation.state"].items()
        }
    preprocess, postprocess = make_smolvla_pre_post_processors(config, stats)
    policy = SmolVLAPolicy.from_pretrained(base, config=config, strict=True, local_files_only=True)
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, betas=(0.9, 0.95), fused=True)
    torch.cuda.reset_peak_memory_stats()
    loop_started = time.monotonic()
    losses, checkpoints = [], []
    batches = iter(loader)
    for step in range(1, steps + 1):
        sample = next(batches, None)
        if sample is None:
            batches = iter(loader)
            sample = next(batches)
        inputs = preprocess(sample)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy(inputs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % 25 == 0:
            print(f"step={step} loss={sum(losses[-25:]) / len(losses[-25:]):.5f} "
                  f"elapsed_s={time.monotonic() - loop_started:.1f}", flush=True)
        if checkpoint_every and step < steps and step % checkpoint_every == 0:
            path = output / "checkpoints" / f"step-{step:06d}" / "weights"
            save_weights(policy, preprocess, postprocess, base, path)
            checkpoints.append(step)
            print(f"saved checkpoint at step {step}", flush=True)
        if time.monotonic() - started >= max_seconds:
            break
    torch.cuda.synchronize()
    loop_seconds = time.monotonic() - loop_started
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    policy.eval().to(device="cpu", dtype=torch.bfloat16)
    save_weights(policy, preprocess, postprocess, base, output / "weights")
    result = {
        "steps": len(losses), "batch_size": batch, "learning_rate": learning_rate, "seed": seed,
        "frames": len(dataset), "episodes": dataset.num_episodes, "chunk": CHUNK,
        **({"feedback_prefix": feedback_prefix, "training_queries": len(samples), "training_action": action_key}
           if feedback_prefix else {}),
        **({"tracking_error_input": True} if tracking_error_input else {}),
        **({"phase_balanced": True, "phase_query_counts": phase_counts} if phase_balanced else {}),
        "loss_first": losses[0], "loss_last_25_mean": sum(losses[-25:]) / len(losses[-25:]),
        "loop_seconds": loop_seconds, "train_seconds": time.monotonic() - started,
        "peak_allocated_gpu_mib": round(peak_mib, 1), "gpu": torch.cuda.get_device_name(),
        "checkpoint_steps": checkpoints,
    }
    (output / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-seconds", type=int, default=5400)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--feedback-prefix", type=int, default=0)
    parser.add_argument("--tracking-error-input", action="store_true")
    parser.add_argument("--phase-balanced", action="store_true")
    print(json.dumps(train(**vars(parser.parse_args())), indent=2), flush=True)
