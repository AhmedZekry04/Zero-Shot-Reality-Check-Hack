"""Serve a BC or goal-conditioned chunk predictor from its offline checkpoint."""
from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
from typing import Any

from rc_sdk.policy import Policy


def weights_dir() -> Path:
    """The runner exports RC_WEIGHTS_DIR=/weights; load only from there, never from the network."""
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class BCPolicy(Policy):
    limit_motion = False

    def load(self) -> None:
        import torch
        from safetensors.torch import load_file

        from policy.goal_net import GOAL_ARCHES, make_network
        from policy.net import IMG_H, IMG_W, PROP_DIM

        root = weights_dir()
        path = root / "model.safetensors"
        if not path.is_file():
            raise RuntimeError(f"{path} is missing: put model.safetensors in your Hugging Face model")
        cfg_path = root / "config.json"
        self.cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        self.exec_steps = int(self.cfg.get("exec_steps", 4))
        self.safety_guard = self.cfg.get("safety_guard", not self.limit_motion)
        self.flange_speed_cap = float(self.cfg.get("flange_speed_cap", 0.50))
        if not isinstance(self.safety_guard, bool) or not math.isfinite(self.flange_speed_cap) or not (
                0 < self.flange_speed_cap < 0.60):
            raise ValueError("safety_guard must be boolean and flange_speed_cap must be between 0 and 0.60 m/s")
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        arch = self.cfg.get("arch", "bc")
        arch = "bc" if arch == "BCNet" else arch
        self.bc_image_size = tuple(self.cfg.get("bc_image_size", (IMG_W, IMG_H)))
        if self.bc_image_size != (IMG_W, IMG_H) and (arch != "bc" or self.bc_image_size != (256, 144)):
            raise ValueError("only plain BC supports the additional 256x144 input resolution")
        self.uses_goal = arch in GOAL_ARCHES
        self.motion_episode = None
        self.net = make_network(arch)
        self.net.load_state_dict(load_file(str(path)))
        self.net.to(self.dev).eval()
        # Warm up once so the first judged /act does not pay for CUDA initialisation.
        with torch.inference_mode():
            img = torch.zeros(1, 9, *reversed(self.bc_image_size), device=self.dev)
            self.net(img, torch.zeros(1, PROP_DIM, device=self.dev), *((img,) if self.uses_goal else ()))
        print(f"[bc] loaded {path} on {self.dev}; exec_steps={self.exec_steps}", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        import numpy as np
        from PIL import Image

        from policy.net import CAMS

        def images(field):
            frames = []
            for cam in CAMS:
                img = Image.open(io.BytesIO(base64.b64decode(obs[field][cam]))).convert("RGB")
                frames.append(np.asarray(img.resize(self.bc_image_size, Image.BILINEAR)))
            return np.concatenate(frames, 2)

        proprio = obs.get("proprio") or {}
        actions = self.predict(images("images"), proprio.get("joint_pos", [0.0] * 6), proprio.get("gripper", 1.0),
                               obs.get("instruction", ""), images("goal") if self.uses_goal else None)
        if self.safety_guard or self.limit_motion:
            from policy.skills import MotionLimiter

            episode = obs["episode_id"]
            if episode != self.motion_episode or obs["step"] == 0:
                self.motion_episode, self.motion = episode, MotionLimiter()
            joints = np.asarray(proprio["joint_pos"], dtype=float)
            if self.safety_guard:
                velocity = np.asarray(proprio["joint_vel"], dtype=float)
                deltas = self.motion.guard_chunk(joints, velocity, obs["step"],
                                                  (a["values"] for a in actions), self.flange_speed_cap)
                for action, delta in zip(actions, deltas, strict=True):
                    action["values"] = delta.tolist()
            else:
                for action in actions:
                    delta = self.motion.step(joints, action["values"])
                    action["values"] = delta.tolist()
                    joints = joints + delta
        return {"type": "action_chunk", "actions": actions}

    def predict(self, frames, joints, gripper, instruction, goal_frames=None):
        from policy.net import MAX_STEP, make_prop

        torch = self.torch

        def tensor(image):
            width, height = self.bc_image_size
            if image.shape != (height, width, 9):
                raise ValueError(f"checkpoint expects {height}x{width}x9 camera input, got {image.shape}")
            return torch.from_numpy(image).permute(2, 0, 1)[None].float().div(255.0).to(self.dev)

        im = tensor(frames)
        goal = (tensor(goal_frames),) if self.uses_goal else ()
        prop = make_prop(joints, gripper, instruction)
        with torch.inference_mode():
            out = self.net(im, torch.tensor([prop], dtype=torch.float32, device=self.dev), *goal)[0].float().cpu().numpy()
        actions = []
        for row in out[: self.exec_steps]:
            values = [float(max(-1.0, min(1.0, v)) * MAX_STEP) for v in row[:6]]
            actions.append({"type": "joint_delta", "values": values, "gripper": 1.0 if row[6] >= 0.5 else 0.0})
        return actions


class LimitedBCPolicy(BCPolicy):
    limit_motion = True
