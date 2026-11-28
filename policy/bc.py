"""Behaviour-cloning policy behind the Reality Check contract (schema v3).

Loads /weights/model.safetensors (policy/net.py BCNet) and /weights/config.json, decodes the three current
camera JPEGs, and returns the first `exec_steps` actions of the predicted 16-step chunk. The goal views are
not used yet.
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from rc_sdk.policy import Policy


def weights_dir() -> Path:
    """The runner exports RC_WEIGHTS_DIR=/weights; load only from there, never from the network."""
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class BCPolicy(Policy):
    def load(self) -> None:
        import torch
        from safetensors.torch import load_file

        from policy.net import IMG_H, IMG_W, PROP_DIM, BCNet

        root = weights_dir()
        path = root / "model.safetensors"
        if not path.is_file():
            raise RuntimeError(f"{path} is missing: put model.safetensors in your Hugging Face model")
        cfg_path = root / "config.json"
        self.cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        self.exec_steps = int(self.cfg.get("exec_steps", 4))
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = BCNet()
        self.net.load_state_dict(load_file(str(path)))
        self.net.to(self.dev).eval()
        # Warm up once so the first judged /act does not pay for CUDA initialisation.
        with torch.inference_mode():
            self.net(torch.zeros(1, 9, IMG_H, IMG_W, device=self.dev), torch.zeros(1, PROP_DIM, device=self.dev))
        print(f"[bc] loaded {path} on {self.dev}; exec_steps={self.exec_steps}", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        import numpy as np
        from PIL import Image

        from policy.net import CAMS, IMG_H, IMG_W, MAX_STEP, make_prop

        torch = self.torch
        frames = []
        for cam in CAMS:
            img = Image.open(io.BytesIO(base64.b64decode(obs["images"][cam]))).convert("RGB")
            frames.append(np.asarray(img.resize((IMG_W, IMG_H), Image.BILINEAR)))
        im = torch.from_numpy(np.concatenate(frames, 2)).permute(2, 0, 1)[None].float().div(255.0).to(self.dev)
        proprio = obs.get("proprio") or {}
        prop = make_prop(proprio.get("joint_pos", [0.0] * 6), proprio.get("gripper", 1.0), obs.get("instruction", ""))
        with torch.inference_mode():
            out = self.net(im, torch.tensor([prop], dtype=torch.float32, device=self.dev))[0].float().cpu().numpy()
        actions = []
        for row in out[: self.exec_steps]:
            values = [float(max(-1.0, min(1.0, v)) * MAX_STEP) for v in row[:6]]
            actions.append({"type": "joint_delta", "values": values, "gripper": 1.0 if row[6] >= 0.5 else 0.0})
        return {"type": "action_chunk", "actions": actions}
