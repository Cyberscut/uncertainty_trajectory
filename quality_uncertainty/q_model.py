from __future__ import annotations

import torch
from torch import nn


class TrajectoryQualityNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        conv_dim: int = 48,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(input_dim, conv_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            conv_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.motion_head = nn.Linear(hidden_dim, 1)
        self.geometry_head = nn.Linear(hidden_dim, 1)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.temporal(inputs.transpose(1, 2)).transpose(1, 2)
        encoded, _ = self.gru(encoded)
        encoded = self.dropout(encoded)
        return {
            "q_motion": torch.sigmoid(self.motion_head(encoded).squeeze(-1)),
            "q_geometry": torch.sigmoid(
                self.geometry_head(encoded).squeeze(-1)
            ),
        }
