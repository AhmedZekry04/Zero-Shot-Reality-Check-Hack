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


def frame_triplet(field):
    images = []
    for cam in CAMERAS:
        with Image.open(BytesIO(base64.b64decode(field[cam]))) as image:
            images.append(np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)))
    return np.stack(images)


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
    def landmarks(self, frames):
        if not self.keypoints:
            raise ValueError("landmark inference requires keypoint weights")
        maps, visibility, corrections = self.model(torch.from_numpy(frames[None]).to(self.device))
        return decode(maps)[0].cpu().numpy(), visibility[0].sigmoid().cpu().numpy(), corrections[0].cpu().numpy()

    @torch.inference_mode()
    def estimate(self, obs: dict, *, goal: bool = False) -> dict[str, PoseEstimate]:
        if goal and not self.supports_goal:
            raise ValueError("pose checkpoint was not trained on goal views")
        if goal:
            try:
                frames = frame_triplet(obs["goal"])
            except KeyError as exc:
                raise ValueError("goal pose inference requires all goal images") from exc
        else:
            frames = frame_triplet(obs["images"])
        joints = [0.0] * 6 if goal else obs["proprio"]["joint_pos"]
        if self.keypoints:
            pixels, visibility, corrections = self.landmarks(frames)
            cameras = calibrated_rig(joints, corrections)
            probabilities, xyz, axis = reconstruct(pixels, visibility, cameras, goal=goal)
            return {name: PoseEstimate(float(p), pos, direction)
                    for name, p, pos, direction in zip(self.part_ids, probabilities, xyz, axis, strict=True)}
        logits, xyz, axis = self.model(
            torch.from_numpy(frames[None]).to(self.device),
            torch.tensor([joints], dtype=torch.float32, device=self.device),
            torch.tensor([goal], device=self.device),
        )
        return {name: PoseEstimate(float(p), pos, direction)
                for name, p, pos, direction in zip(self.part_ids, logits[0].sigmoid().cpu().numpy(),
                                                   xyz[0].cpu().numpy(), axis[0].cpu().numpy(), strict=True)}
