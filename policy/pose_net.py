"""Three-view fastener pose regression in the robot base frame."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

CAMERAS = ("left", "wrist", "right")
WIDTH, HEIGHT = 256, 144


class PoseNet(nn.Module):
    def __init__(self, num_parts: int):
        super().__init__()
        self.views = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 10)), nn.Flatten(),
            nn.Linear(64 * 6 * 10, 192), nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * 192 + 7, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, num_parts * 7),
        )
        self.num_parts = num_parts
        self.register_buffer("origin", torch.tensor([0.8, -0.25, -0.12]), persistent=False)

    def forward(self, images, joints, is_goal):
        """Accept uint8 (B, 3, H, W, 3) views and the observed current arm joints."""
        batch = len(images)
        images = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0
        views = self.views(images).reshape(batch, -1)
        joints = torch.where(is_goal[:, None], 0.0, joints) / torch.pi
        out = self.head(torch.cat((views, joints, is_goal[:, None].float()), dim=-1))
        out = out.reshape(batch, self.num_parts, 7).float()
        return out[..., 0], self.origin + out[..., 1:4] * 0.2, F.normalize(out[..., 4:7], dim=-1)
