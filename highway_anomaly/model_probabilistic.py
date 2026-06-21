"""Feature-level heteroscedastic probabilistic trajectory autoencoder."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


def _head(d_model: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_model // 2),
        nn.ReLU(),
        nn.Linear(d_model // 2, output_dim),
    )


class ProbabilisticTrajectoryAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.mean_head = _head(d_model, input_dim)
        self.logvar_head = _head(d_model, input_dim)
        nn.init.zeros_(self.logvar_head[-1].weight)
        nn.init.zeros_(self.logvar_head[-1].bias)

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.transformer_encoder(self.pos_encoder(self.embedding(src)))
        return self.mean_head(encoded), self.logvar_head(encoded)

    def freeze_logvar(self, frozen: bool = True) -> None:
        for parameter in self.logvar_head.parameters():
            parameter.requires_grad = not frozen

    def load_legacy_ae(self, checkpoint: str | Path, map_location: str | torch.device = "cpu") -> None:
        """Load the existing deterministic AE backbone and reconstruction head."""
        legacy = torch.load(checkpoint, map_location=map_location)
        mapped = {}
        for key, value in legacy.items():
            if key.startswith("output_layer."):
                mapped[key.replace("output_layer.", "mean_head.")] = value
            elif key.startswith(("embedding.", "pos_encoder.", "transformer_encoder.")):
                mapped[key] = value
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        allowed_missing = {key for key in missing if key.startswith("logvar_head.")}
        actual_missing = set(missing).difference(allowed_missing)
        if actual_missing or unexpected:
            raise RuntimeError(
                f"Legacy checkpoint mapping failed. missing={sorted(actual_missing)}, "
                f"unexpected={sorted(unexpected)}"
            )


def gaussian_nll_evidence(
    target: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
    logvar_min: float = -6.0,
    logvar_max: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    clamped = torch.clamp(logvar, min=logvar_min, max=logvar_max)
    evidence = 0.5 * (torch.exp(-clamped) * (target - mean).pow(2) + clamped)
    return evidence, clamped

