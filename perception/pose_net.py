"""Shared-weight multi-view ResNet-18 heads for fixture-relative pose perception."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class PoseNet(nn.Module):
    def __init__(self, slots: int, *, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.trunk = nn.Sequential(*list(backbone.children())[:-1])
        self.fusion = nn.Sequential(
            nn.Linear(3 * 512 + 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
        )
        self.fixture_head = nn.Linear(512, 4)
        self.presence_head = nn.Linear(512, slots)
        self.position_head = nn.Linear(512, slots * 3)
        self.axis_head = nn.Linear(512, slots * 3)
        self.yaw_head = nn.Linear(512, slots * 2)
        self.pose_head = nn.Linear(512, slots * 6)
        self.wrist_offset_head = nn.Linear(512, 3)
        self.slots = slots

    def forward(self, images: torch.Tensor, joint_pos: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, views, channels, height, width = images.shape
        features = self.trunk(images.reshape(batch * views, channels, height, width)).flatten(1)
        fused = self.fusion(torch.cat((features.reshape(batch, views * 512), joint_pos), dim=1))
        return {
            "fixture": self.fixture_head(fused),
            "presence": self.presence_head(fused),
            "relative_positions": self.position_head(fused).reshape(batch, self.slots, 3),
            "axes": self.axis_head(fused).reshape(batch, self.slots, 3),
            "yaws": self.yaw_head(fused).reshape(batch, self.slots, 2),
            "pose_classes": self.pose_head(fused).reshape(batch, self.slots, 6),
            "wrist_offset": self.wrist_offset_head(fused),
        }
