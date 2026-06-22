"""Controlled deterministic/Gaussian future-prediction ReconPred models."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


def _reconstruction_head(d_model: int, input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_model // 2),
        nn.ReLU(),
        nn.Linear(d_model // 2, input_dim),
    )


def _prediction_head(
    d_model: int, pred_len: int, input_dim: int
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.ReLU(),
        nn.Linear(d_model, pred_len * input_dim),
    )


class _ReconPredBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        pred_len: int = 5,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.pred_len = pred_len
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.reconstruction_head = _reconstruction_head(d_model, input_dim)
        self.prediction_mean_head = _prediction_head(
            d_model, pred_len, input_dim
        )

    def encode(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.transformer_encoder(
            self.pos_encoder(self.embedding(src))
        )
        reconstruction = self.reconstruction_head(encoded)
        return reconstruction, encoded[:, -1]

    def predict_mean(self, context: torch.Tensor) -> torch.Tensor:
        return self.prediction_mean_head(context).view(
            context.size(0), self.pred_len, self.input_dim
        )


class DeterministicFutureReconPred(_ReconPredBackbone):
    """Strict MSE future-prediction control."""

    def forward(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reconstruction, context = self.encode(src)
        return reconstruction, self.predict_mean(context)


class GaussianFutureReconPred(_ReconPredBackbone):
    """Predict diagonal Gaussian parameters for unseen future features."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prediction_logvar_head = _prediction_head(
            self.d_model, self.pred_len, self.input_dim
        )
        nn.init.zeros_(self.prediction_logvar_head[-1].weight)
        nn.init.zeros_(self.prediction_logvar_head[-1].bias)

    def forward(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reconstruction, context = self.encode(src)
        mean = self.predict_mean(context)
        logvar = self.prediction_logvar_head(context).view(
            src.size(0), self.pred_len, self.input_dim
        )
        return reconstruction, mean, logvar


def gaussian_future_evidence(
    target: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
    logvar_min: float = -6.0,
    logvar_max: float = 4.0,
) -> dict[str, torch.Tensor]:
    clamped = torch.clamp(logvar, logvar_min, logvar_max)
    residual_sq = (target - mean).pow(2)
    standardized = torch.exp(-clamped) * residual_sq
    nll = 0.5 * (standardized + clamped)
    return {
        "mu_mse": residual_sq,
        "standardized": standardized,
        "logvar": clamped,
        "nll": nll,
        "variance": torch.exp(clamped),
    }
