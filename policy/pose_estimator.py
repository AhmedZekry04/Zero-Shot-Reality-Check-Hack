"""Offline inference from schema-v3 frames and robot proprioception."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from .camera_geometry import calibrated_rig
from .keypoints import KeypointNet, decode, reconstruct
from .pose_net import CAMERAS, HEIGHT, WIDTH, PoseNet


@dataclass(frozen=True)
class PoseEstimate:
    probability: float
    position: np.ndarray
    axis: np.ndarray


class PoseEstimator:
    def __init__(self, weights: Path, *, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        metadata = json.loads((weights / "pose.json").read_text())
        self.part_ids = metadata["parts"]
        self.keypoints = metadata.get("method") == "keypoints-v2"
        self.supports_goal = (metadata.get("train_samples", {}).get("goal", 0) > 0
                              if self.keypoints else metadata.get("supports_goal", True))
        self.model = (KeypointNet if self.keypoints else PoseNet)(len(self.part_ids))
        self.model.load_state_dict(load_file(str(weights / "pose.safetensors")))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def estimate(self, obs: dict, *, goal: bool = False) -> dict[str, PoseEstimate]:
        if goal and not self.supports_goal:
            raise ValueError("Pose checkpoint was not trained on goal views")
        field = obs["goal" if goal else "images"]
        images = []
        for cam in CAMERAS:
            with Image.open(BytesIO(base64.b64decode(field[cam]))) as image:
                images.append(np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)))
        triplet = torch.from_numpy(np.stack(images)[None]).to(self.device)
        joints = [0.0] * 6 if goal else obs["proprio"]["joint_pos"]
        if self.keypoints:
            maps, visibility, corrections = self.model(triplet)
            cameras = calibrated_rig(joints, corrections[0].cpu().numpy())
            probabilities, xyz, axis = reconstruct(decode(maps)[0].cpu().numpy(),
                                                   visibility[0].sigmoid().cpu().numpy(), cameras, goal=goal)
            return {name: PoseEstimate(float(p), pos, direction)
                    for name, p, pos, direction in zip(self.part_ids, probabilities, xyz, axis, strict=True)}
        logits, xyz, axis = self.model(
            triplet, torch.tensor([joints], dtype=torch.float32, device=self.device),
            torch.tensor([goal], device=self.device),
        )
        return {name: PoseEstimate(float(p), pos, direction)
                for name, p, pos, direction in zip(self.part_ids, logits[0].sigmoid().cpu().numpy(),
                                                   xyz[0].cpu().numpy(), axis[0].cpu().numpy(), strict=True)}
