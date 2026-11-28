"""Offline UR12e π0.5 policy fine-tuned on current and goal views (training/pi05/train.py)."""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
import numpy as np
from PIL import Image
from rc_sdk.policy import Policy
from safetensors.torch import load_file
from sentencepiece import SentencePieceProcessor
import torch

from .skills import square_rgb

SIZE = 224
MAX_STEP = 0.05
GOAL_SOURCE = (256, 144)


def decode(text):
    with Image.open(BytesIO(base64.b64decode(text))) as image:
        return image.convert("RGB")


class PI05GoalPolicy(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / os.environ.get("RC_PI05_SUBDIR", "pi05")
        meta = json.loads((root / "ur12e.json").read_text())
        config = PI05Config.from_pretrained(root, local_files_only=True, cli_overrides=["--device=cpu"])
        config.dtype = torch.bfloat16
        config.gradient_checkpointing = False
        config.num_inference_steps = int(os.environ.get("RC_PI05_STEPS", config.num_inference_steps))
        with torch.device("cuda"):
            net = PI05Policy(config)
        net.load_state_dict(load_file(root / "model.safetensors", device="cuda"), strict=False)
        self.net = net.to(device="cuda").eval()
        self.cams, self.goals, self.chunk = meta["cams"], meta["goals"], meta["chunk"]
        self.execute = int(os.environ.get("RC_PI05_EXECUTE", self.chunk))
        self.low, self.high = np.array(meta["state_bounds"], dtype=np.float32)
        self.keys = list(config.image_features)
        self.cap = config.tokenizer_max_length
        self.tokenizer = SentencePieceProcessor(model_file=str(root / "paligemma_tokenizer.model"))
        self.noise_size = (1, self.chunk, config.max_action_dim)
        self.goal_cache = {}
        torch.cuda.synchronize()

    def views(self, obs):
        frames = [square_rgb(decode(obs["images"][c]), SIZE) for c in self.cams]
        if self.goals:
            episode = obs["episode_id"]
            if episode not in self.goal_cache:
                self.goal_cache = {episode: [square_rgb(decode(obs["goal"][c]).resize(GOAL_SOURCE,
                                                                                     Image.Resampling.BILINEAR), SIZE)
                                             for c in self.cams]}
            frames += self.goal_cache[episode]
        rgb = torch.from_numpy(np.stack([np.asarray(f) for f in frames])).to("cuda")
        return rgb.permute(0, 3, 1, 2).float().div_(255)[:, None]

    @torch.inference_mode()
    def act(self, obs):
        batch = dict(zip(self.keys, self.views(obs), strict=True))
        state = np.array([*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]], dtype=np.float32)
        scaled = np.clip((state - self.low) / np.maximum(self.high - self.low, 1e-6), 0, 1)
        bins = np.minimum((scaled * 256).astype(np.int32), 255)
        text = " ".join(obs["instruction"].replace("_", " ").split())
        tokens = self.tokenizer.encode(f"Task: {text}, State: {' '.join(map(str, bins))};\nAction: ",
                                       add_bos=True)[:self.cap]
        ids = torch.zeros((1, self.cap), dtype=torch.long, device="cuda")
        ids[0, :len(tokens)] = torch.tensor(tokens, device="cuda")
        batch[OBS_LANGUAGE_TOKENS] = ids
        batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.arange(self.cap, device="cuda")[None] < len(tokens)
        seed = int.from_bytes(hashlib.blake2b(f"{obs['episode_id']}:{obs['step']}".encode(), digest_size=8).digest(),
                              "big")
        noise = torch.randn(self.noise_size, generator=torch.Generator(device="cuda").manual_seed(seed),
                            device="cuda")
        out = self.net.predict_action_chunk(batch, noise=noise)[0, :self.execute, :7].float().cpu().numpy()
        if not np.isfinite(out).all():
            raise RuntimeError("π0.5 predicted nonfinite actions")
        deltas = np.clip(out[:, :6], -1, 1) * MAX_STEP
        grip = (out[:, 6] >= 0).astype(float)
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": d.tolist(), "gripper": float(g)} for d, g in zip(deltas, grip)]}
