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

from .camera_geometry import POSITION_SCALE, ROTATION_SCALE, calibrated_rig
from .keypoints import KeypointNet, decode, reconstruct
from .pose_net import CAMERAS, HEIGHT, WIDTH, PoseNet


@dataclass(frozen=True)
class PoseEstimate:
    probability: float
    position: np.ndarray
    axis: np.ndarray


@dataclass(frozen=True)
class RGBViews:
    standard: np.ndarray
    wrist: np.ndarray


def frame_triplet(field, *, native_wrist=False):
    images = []
    wrist = None
    for cam in CAMERAS:
        with Image.open(BytesIO(base64.b64decode(field[cam]))) as image:
            rgb = image.convert("RGB")
            images.append(np.asarray(rgb.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)))
            if cam == "wrist" and native_wrist and rgb.width >= 512 and rgb.height >= 288:
                wrist = np.asarray(rgb.resize((512, 288), Image.Resampling.BILINEAR))
    standard = np.stack(images)
    return RGBViews(standard, wrist) if wrist is not None else standard


def standard_frames(frames):
    return frames.standard if isinstance(frames, RGBViews) else frames


class PoseEstimator:
    def __init__(self, weights: Path, *, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        metadata = json.loads((weights / "pose.json").read_text())
        self.part_ids = metadata["parts"]
        self.keypoints = metadata.get("method") == "keypoints-v2"
        self.native_wrist = self.keypoints and metadata.get("wrist_resolution") == [512, 288]
        self.metric_offsets = self.keypoints and metadata.get("collection") == "perception-scenes-v2"
        self.learned_calibration = metadata.get("learned_calibration", {}) if self.metric_offsets else {}
        self.recall_decoder = self.metric_offsets and metadata.get("recall_decoder") == "multiview"
        self.supports_goal = (metadata.get("train_samples", {}).get("goal", 0) > 0
                              if self.keypoints else metadata.get("supports_goal", True))
        self.model = (KeypointNet if self.keypoints else PoseNet)(len(self.part_ids))
        self.model.load_state_dict(load_file(str(weights / "pose.safetensors")))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def side_correction(self, frames):
        _, _, offsets = self.model(torch.from_numpy(frames[None, [0, 2]]).to(self.device))
        return self._normalize_offsets(offsets[0].cpu().numpy())

    def _normalize_offsets(self, offsets):
        if self.metric_offsets:
            return offsets / ([POSITION_SCALE] * 3 + [ROTATION_SCALE] * 3)
        return offsets

    def _ordered_landmarks(self, xy, probability, offsets):
        if self.metric_offsets:
            bolts = [i for i, part in enumerate(self.part_ids) if part.startswith("bolt_")]
            # Scene labels order bolt endpoints opposite to the controller's +X convention.
            xy[:, bolts, 1:] = xy[:, bolts, 1:][:, :, ::-1]
            probability[:, bolts, 1:] = probability[:, bolts, 1:][:, :, ::-1]
        return xy, probability, offsets

    @torch.inference_mode()
    def landmarks(self, frames):
        if not self.keypoints:
            raise ValueError("landmark inference requires keypoint weights")
        if isinstance(frames, RGBViews):
            maps, visibility, corrections = self.model(torch.from_numpy(frames.standard[None, [0, 2]]).to(self.device))
            wrist_maps, wrist_vis, _ = self.model(torch.from_numpy(frames.wrist[None, None]).to(self.device))
            xy = np.insert(decode(maps)[0].cpu().numpy(), 1, decode(wrist_maps)[0, 0].cpu().numpy(), axis=0)
            probability = np.insert(visibility[0].sigmoid().cpu().numpy(), 1,
                                    wrist_vis[0, 0].sigmoid().cpu().numpy(), axis=0)
            offsets = np.insert(self._normalize_offsets(corrections[0].cpu().numpy()), 1, 0., axis=0)
            return self._ordered_landmarks(xy, probability, offsets)
        maps, visibility, corrections = self.model(torch.from_numpy(frames[None]).to(self.device))
        return self._ordered_landmarks(decode(maps)[0].cpu().numpy(), visibility[0].sigmoid().cpu().numpy(),
                                       self._normalize_offsets(corrections[0].cpu().numpy()))

    @torch.inference_mode()
    def estimate(self, obs: dict, *, goal: bool = False) -> dict[str, PoseEstimate]:
        if goal and not self.supports_goal:
            raise ValueError("pose checkpoint was not trained on goal views")
        if goal:
            try:
                frames = frame_triplet(obs["goal"], native_wrist=self.native_wrist)
            except KeyError as exc:
                raise ValueError("goal pose inference requires all goal images") from exc
        else:
            frames = frame_triplet(obs["images"], native_wrist=self.native_wrist)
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
