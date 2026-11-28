"""Visuomotor behaviour-cloning network shared by training (tools/train_bc.py) and the policy (policy/bc.py).

Inputs: the three current camera views (downscaled to 96x54), proprio (joint positions relative to home +
gripper opening) and keyword features of the instruction. Output: a chunk of 16 actions, each six joint
deltas normalised by the 0.05 rad step limit plus an absolute gripper target.
"""
from __future__ import annotations

import torch
from torch import nn

CHUNK, ACT_DIM = 16, 7
IMG_W, IMG_H = 96, 54
CAMS = ("wrist", "left", "right")
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
MAX_STEP = 0.05
KEYWORDS = ("tray", "hole", "pocket", "bolt", "nut", "washer")
PROP_DIM = 7 + len(KEYWORDS)


def instruction_features(text: str) -> list[float]:
    t = (text or "").lower()
    return [1.0 if k in t else 0.0 for k in KEYWORDS]


def make_prop(joint_pos, gripper: float, instruction: str) -> list[float]:
    return [float(q) - h for q, h in zip(joint_pos, HOME_Q)] + [float(gripper)] + instruction_features(instruction)


class SpatialSoftmax(nn.Module):
    """Per-channel expected (x, y) image coordinates: precise, translation-aware keypoints."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        attn = torch.softmax(x.flatten(2), dim=-1).view(b, c, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        return torch.cat([(attn.sum(2) * xs).sum(-1), (attn.sum(3) * ys).sum(-1)], dim=1)  # b x 2c


def _conv(cin: int, cout: int, k: int, s: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2), nn.GroupNorm(8, cout), nn.SiLU())


class CameraEncoder(nn.Module):
    def __init__(self, keypoints: int = 32) -> None:
        super().__init__()
        self.trunk = nn.Sequential(_conv(3, 32, 5, 2), _conv(32, 64, 3, 1), _conv(64, 64, 3, 1))  # 27 x 48
        self.kp = nn.Conv2d(64, keypoints, 1)
        self.ss = SpatialSoftmax()
        self.out_dim = 2 * keypoints + 64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.trunk(x)
        return torch.cat([self.ss(self.kp(f)), f.mean((2, 3))], dim=1)


class BCNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = CameraEncoder()
        self.cam_embed = nn.Parameter(torch.zeros(len(CAMS), self.enc.out_dim))
        self.head = nn.Sequential(
            nn.Linear(len(CAMS) * self.enc.out_dim + PROP_DIM, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, CHUNK * ACT_DIM))

    def forward(self, img: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        """img: B x 9 x 54 x 96 in [0, 1] (wrist, left, right stacked); prop: B x PROP_DIM.
        Returns B x 16 x 7: joint deltas / MAX_STEP, then the gripper target."""
        b = img.shape[0]
        cams = img.reshape(b * len(CAMS), 3, IMG_H, IMG_W)  # reshape: inputs may be non-contiguous
        feats = self.enc(cams).view(b, len(CAMS), -1) + self.cam_embed
        return self.head(torch.cat([feats.flatten(1), prop], 1)).view(b, CHUNK, ACT_DIM)
