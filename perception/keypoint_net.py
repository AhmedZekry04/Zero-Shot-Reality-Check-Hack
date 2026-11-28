"""Stride-four, per-view keypoint heatmaps with a shared ResNet-18 FPN."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class KeypointNet(nn.Module):
    def __init__(self, keypoint_count: int, *, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        channels = 128
        self.lateral2 = nn.Conv2d(64, channels, 1)
        self.lateral3 = nn.Conv2d(128, channels, 1)
        self.lateral4 = nn.Conv2d(256, channels, 1)
        self.lateral5 = nn.Conv2d(512, channels, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(channels, keypoint_count, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("KeypointNet expects images with shape (B, 3, H, W)")
        input_height, input_width = images.shape[-2:]
        x = self.stem(images)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear",
                                                 align_corners=False)
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear",
                                                 align_corners=False)
        p2 = self.lateral2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear",
                                                 align_corners=False)
        heatmaps = self.head(self.smooth(p2))
        expected = (input_height // 4, input_width // 4)
        if heatmaps.shape[-2:] != expected:
            heatmaps = F.interpolate(heatmaps, size=expected, mode="bilinear", align_corners=False)
        return heatmaps
