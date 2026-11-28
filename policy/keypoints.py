"""Per-view fastener heatmaps decoded by calibrated ray intersection."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .camera_geometry import project, triangulate

POINTS = 3


class KeypointNet(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 5, dilation=2, padding=4), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.heatmaps = nn.Conv2d(64, parts * POINTS, 1)
        self.visibility = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, parts * POINTS))
        self.calibration = nn.Sequential(nn.AdaptiveAvgPool2d((6, 10)), nn.Flatten(),
                                         nn.Linear(64 * 6 * 10, 96), nn.SiLU(), nn.Linear(96, 6))

    def forward(self, images):
        batch, views = images.shape[:2]
        image = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        features = self.encoder(image)
        heatmaps = self.heatmaps(features).float()
        return (heatmaps.reshape(batch, views, self.parts, POINTS, *heatmaps.shape[-2:]),
                self.visibility(features).reshape(batch, views, self.parts, POINTS).float(),
                self.calibration(features).reshape(batch, views, 6).float())


def decode(heatmaps):
    height, width = heatmaps.shape[-2:]
    flat = heatmaps.flatten(-2)
    peak = flat.argmax(-1)
    x, y = peak % width, peak // width
    xx, yy = torch.meshgrid(torch.arange(width, device=flat.device),
                            torch.arange(height, device=flat.device), indexing="xy")
    local = ((xx.flatten() - x[..., None]).abs() <= 1) & ((yy.flatten() - y[..., None]).abs() <= 1)
    probs = flat.masked_fill(~local, -torch.inf).softmax(-1)
    u = (probs * (xx.flatten() + 0.5)).sum(-1) / width
    v = (probs * (yy.flatten() + 0.5)).sum(-1) / height
    return torch.stack((u, v), -1)


def reconstruct(pixels, confidence, cameras, goal=False):
    eligible = np.array([True, not goal, True])
    parts = pixels.shape[1]
    xyz, axis, present = np.zeros((parts, 3)), np.zeros((parts, 3)), np.zeros(parts)
    for part in range(parts):
        points, quality = [], []
        for k in range(POINTS):
            weights = confidence[:, part, k]
            use = eligible & (weights >= 0.25)
            point = triangulate(pixels[use, part, k], cameras[use], weights[use])
            if point is None:
                break
            residual = [np.linalg.norm(project(point, cam)[0] - pixel)
                        for cam, pixel in zip(cameras[use], pixels[use, part, k], strict=True)]
            if max(residual) > 0.06 and use[1] and use.sum() == 3:
                pair = eligible & (np.arange(3) != 1)
                point = triangulate(pixels[pair, part, k], cameras[pair], weights[pair])
                if point is None:
                    break
                residual = [np.linalg.norm(project(point, cam)[0] - pixel)
                            for cam, pixel in zip(cameras[pair], pixels[pair, part, k], strict=True)]
            if max(residual) > 0.06:
                break
            points.append(point)
            quality.append(np.sort(weights[use])[-2])
        if len(points) != POINTS:
            continue
        direction = points[2] - points[1]
        if np.linalg.norm(direction) < 0.008:
            continue
        xyz[part] = points[0]
        axis[part] = direction / np.linalg.norm(direction)
        present[part] = min(quality)
    return present, xyz, axis


def keypoint_loss(heatmaps, logits, xy, visible, ignore):
    labeled = ~ignore
    visibility = F.binary_cross_entropy_with_logits(logits[labeled], visible[labeled].float())
    if not visible.any():
        return visibility
    maps = heatmaps[visible]
    log_probs = maps.flatten(1).log_softmax(-1).reshape_as(maps)
    grid = (2 * xy[visible] - 1)[:, None, None]
    return visibility - F.grid_sample(log_probs[:, None], grid, padding_mode="border", align_corners=False).mean()
