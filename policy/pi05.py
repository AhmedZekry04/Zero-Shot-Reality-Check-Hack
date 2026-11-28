"""Offline UR12e π0.5 policy for the small LoRA pilot."""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
import numpy as np
from peft import PeftModel
from PIL import Image
from rc_sdk.policy import Policy
from safetensors.torch import load_file
from sentencepiece import SentencePieceProcessor
import torch

from .net import CAMS, MAX_STEP
from .skills import square_rgb

CHUNK = 16
SIZE = 224


def load_base(root: Path, *, train: bool):
    config = PI05Config.from_pretrained(root, local_files_only=True, cli_overrides=["--device=cpu"])
    config.dtype = torch.bfloat16
    config.chunk_size = config.n_action_steps = CHUNK
    config.train_expert_only = train
    config.gradient_checkpointing = train
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    net = PI05Policy(config)
    weights = load_file(root / "model.safetensors")
    net.load_state_dict(net._convert_openpi_state_dict(weights), strict=True)
    del weights
    return net.to("cuda")


class BatchEncoder:
    def __init__(self, base: Path, config, state_bounds):
        self.tokenizer = SentencePieceProcessor(model_file=str(base / "paligemma_tokenizer.model"))
        self.keys = list(config.image_features)
        self.cap = config.tokenizer_max_length
        self.low, self.high = np.array(state_bounds, dtype=np.float32)

    def encode(self, images, proprio, instructions, device="cuda"):
        count = len(images)
        rgb = torch.from_numpy(images).reshape(count, SIZE, SIZE, len(CAMS), 3)
        rgb = rgb.permute(3, 0, 4, 1, 2).to(device=device, dtype=torch.float32).div_(255)
        batch = dict(zip(self.keys, rgb, strict=True))
        scaled = np.clip((proprio - self.low) / np.maximum(self.high - self.low, 1e-6), 0, 1)
        bins = np.minimum((scaled * 256).astype(np.int32), 255)
        token_rows, lengths = [], []
        for instruction, row in zip(instructions, bins, strict=True):
            text = " ".join(instruction.replace("_", " ").split())
            tokens = self.tokenizer.encode(f"Task: {text}, State: {' '.join(map(str, row))};\nAction: ",
                                           add_bos=True)[:self.cap]
            token_rows.append(tokens + [0] * (self.cap - len(tokens)))
            lengths.append(len(tokens))
        batch[OBS_LANGUAGE_TOKENS] = torch.tensor(token_rows, device=device)
        batch[OBS_LANGUAGE_ATTENTION_MASK] = (torch.arange(self.cap, device=device)[None]
                                              < torch.tensor(lengths, device=device)[:, None])
        return batch


def encode_actions(actions):
    scaled = actions.copy()
    scaled[..., :6] /= MAX_STEP
    scaled[..., 6] = 2 * scaled[..., 6] - 1
    return scaled


def action_chunk(predicted):
    values = np.c_[np.clip(predicted[:, :6], -1, 1) * MAX_STEP, predicted[:, 6] >= 0]
    return {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": row[:6].tolist(), "gripper": float(row[6])} for row in values
    ]}


class PI05PolicyUR12e(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        net = load_base(root / "base", train=False)
        calibration = json.loads((root / "ur12e.json").read_text())
        self.encoder = BatchEncoder(root / "base", net.config, calibration["state_bounds"])
        self.net = PeftModel.from_pretrained(net, root / "adapter", local_files_only=True).eval()
        self.noise_size = (1, CHUNK, net.config.max_action_dim)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def act(self, obs):
        frames = []
        for key in CAMS:
            with Image.open(BytesIO(base64.b64decode(obs["images"][key]))) as image:
                frames.append(np.asarray(square_rgb(image.convert("RGB"), SIZE)))
        state = obs["proprio"]
        batch = self.encoder.encode(np.concatenate(frames, axis=-1)[None],
                                    np.array([[*state["joint_pos"], state["gripper"]]], dtype=np.float32),
                                    [obs["instruction"]])
        seed = int.from_bytes(hashlib.blake2b(f"{obs['episode_id']}:{obs['step']}".encode(), digest_size=8).digest(),
                              "big")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn(self.noise_size, generator=generator, device="cuda")
        out = self.net.base_model.model.predict_action_chunk(batch, noise=noise)[0].float().cpu().numpy()
        if not np.isfinite(out).all():
            raise RuntimeError("π0.5 predicted nonfinite actions")
        return action_chunk(out)
