from __future__ import annotations

import torch
from torch import nn


class Ranker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(5, 32, 3, dilation=1, padding=1),
            nn.Conv1d(32, 32, 3, dilation=2, padding=2),
            nn.Conv1d(32, 32, 3, dilation=4, padding=4),
        ])
        self.act = nn.GELU()
        self.fc = nn.Sequential(
            nn.Linear(32 * 2 + 5, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor, slow: torch.Tensor) -> torch.Tensor:
        x = seq
        for conv in self.convs:
            x = self.act(conv(x))
        x = torch.cat([x[:, :, -1], x.mean(dim=2), slow], dim=1)
        return self.fc(x).squeeze(-1)


def ic_loss(score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    s = score - score.mean()
    t = target - target.mean()
    return -(s * t).sum() / (s.norm() * t.norm() + 1e-8)
