"""Timing-only pi0.5 policy; never apply the unadapted actions to the simulator."""
from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import time

from rc_sdk.policy import Policy

PI05_REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"


class PI05Probe(Policy):
    def load(self):
        import torch
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from safetensors.torch import load_file
        from sentencepiece import SentencePieceProcessor

        started = time.monotonic()
        root = Path(os.environ["RC_WEIGHTS_DIR"])
        self.tokenizer = SentencePieceProcessor(model_file=str(root / "paligemma_tokenizer.model"))
        config = PI05Config.from_pretrained(root, local_files_only=True, cli_overrides=["--device=cpu"])
        config.dtype = torch.bfloat16
        self.net = PI05Policy(config)
        state = load_file(root / "model.safetensors")
        self.net.load_state_dict(self.net._convert_openpi_state_dict(state), strict=True)
        del state
        self.net.to("cuda").eval()
        torch.cuda.synchronize()
        print("PI05_LOAD " + json.dumps({"weights_s": time.monotonic() - started,
                                        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                                        "inference_steps": config.num_inference_steps}), flush=True)
        self.torch = torch

    def act(self, obs):
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
        import numpy as np
        from PIL import Image

        torch = self.torch
        batch = {}
        for key, camera in zip(self.net.config.image_features, ("left", "wrist", "right"), strict=True):
            with Image.open(BytesIO(base64.b64decode(obs["images"][camera]))) as img:
                frame = np.array(img.convert("RGB"))
            batch[key] = torch.from_numpy(frame).permute(2, 0, 1)[None].float().div(255).to("cuda")
        instruction = " ".join(obs["instruction"].replace("_", " ").split())
        # Neutral normalized state: the probe has no UR12e normalization statistics.
        prompt = f"Task: {instruction}, State: {' '.join(['128'] * 7)};\nAction: "
        cap = self.net.config.tokenizer_max_length
        ids = self.tokenizer.encode(prompt, add_bos=True)[:cap]
        batch[OBS_LANGUAGE_TOKENS] = torch.tensor([ids + [0] * (cap - len(ids))], device="cuda")
        batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.arange(cap, device="cuda")[None] < len(ids)
        with torch.inference_mode():
            out = self.net.predict_action_chunk(batch)
            if not torch.isfinite(out).all().item() or out.shape[1] < 16:
                raise RuntimeError(f"invalid pi0.5 action chunk: {out.shape}")
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0} for _ in range(16)
        ]}
