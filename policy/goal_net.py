"""Goal-conditioned chunk predictors sharing the BC observation and action conventions."""
from __future__ import annotations

import torch
from torch import nn

from .net import ACT_DIM, CAMS, CHUNK, IMG_H, IMG_W, PROP_DIM, CameraEncoder

GOAL_ARCHES = ("goal-cnn", "goal-attention")


class GoalCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = CameraEncoder()
        dim = self.enc.out_dim * len(CAMS)
        self.head = nn.Sequential(nn.Linear(dim * 3 + PROP_DIM, 512), nn.SiLU(),
                                  nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, CHUNK * ACT_DIM))

    def forward(self, img: torch.Tensor, prop: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        batch = img.shape[0]
        views = torch.cat((img, goal), dim=1).reshape(-1, 3, IMG_H, IMG_W)
        current, target = self.enc(views).reshape(batch, 2, -1).unbind(1)
        return self.head(torch.cat((current, target, target - current, prop), dim=-1)).reshape(batch, CHUNK, ACT_DIM)


class GoalAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim, height, width = 128, 6, 8
        self.enc = CameraEncoder().trunk
        self.tokens = nn.Sequential(nn.AdaptiveAvgPool2d((height, width)), nn.Conv2d(64, dim, 1), nn.Flatten(2))
        self.source = nn.Parameter(torch.randn(2 * len(CAMS), 1, dim) * 0.02)
        self.position = nn.Parameter(torch.randn(height * width, dim) * 0.02)
        self.query = nn.Parameter(torch.randn(CHUNK, dim) * 0.02)
        self.prop = nn.Linear(PROP_DIM, dim)
        block = nn.TransformerDecoderLayer(dim, nhead=4, dim_feedforward=256, dropout=0, batch_first=True,
                                           norm_first=True)
        self.decode = nn.TransformerDecoder(block, num_layers=2, norm=nn.LayerNorm(dim))
        self.action = nn.Linear(dim, ACT_DIM)

    def forward(self, img: torch.Tensor, prop: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        batch = img.shape[0]
        views = torch.cat((img, goal), dim=1).reshape(-1, 3, IMG_H, IMG_W)
        tokens = self.tokens(self.enc(views)).transpose(1, 2)
        tokens = tokens.reshape(batch, 2 * len(CAMS), *tokens.shape[1:]) + self.source + self.position
        queries = self.query + self.prop(prop).unsqueeze(1)
        return self.action(self.decode(queries, tokens.flatten(1, 2)))


def make_network(arch: str) -> nn.Module:
    from .net import BCNet

    return {"bc": BCNet, "goal-cnn": GoalCNN, "goal-attention": GoalAttention}[arch]()
