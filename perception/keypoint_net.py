"""Stride-four, per-view keypoint heatmaps with a shared ResNet-18 FPN."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)


def _conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = _conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

    def _make_layer(self, channels: int, blocks: int, stride: int):
        downsample = None
        if stride != 1 or self.in_channels != channels:
            downsample = nn.Sequential(
                _conv1x1(self.in_channels, channels, stride),
                nn.BatchNorm2d(channels),
            )
        layers = [_BasicBlock(self.in_channels, channels, stride, downsample)]
        self.in_channels = channels
        layers.extend(_BasicBlock(channels, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)


class KeypointNet(nn.Module):
    def __init__(self, keypoint_count: int, *, pretrained: bool = True):
        super().__init__()
        if pretrained:
            from torchvision.models import ResNet18_Weights, resnet18

            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            backbone = _ResNet18()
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
