from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


VERSIONS = ("v1", "v2", "v3", "v4", "v5", "v6")


class ConvGRUEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(input_dim, 48, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(48, hidden_dim, batch_first=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = self.temporal(inputs.transpose(1, 2)).transpose(1, 2)
        return self.gru(encoded)[0]


class CausalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = 2 * dilation
        self.padding = padding
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
            padding=padding,
        )
        self.norm = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.conv(inputs)
        if self.padding:
            output = output[..., :-self.padding]
        output = self.dropout(torch.nn.functional.gelu(self.norm(output)))
        return inputs + output


class TCNEncoder(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_dim, hidden_dim, 1)
        self.blocks = nn.Sequential(
            *[
                CausalResidualBlock(hidden_dim, dilation, dropout)
                for dilation in (1, 2, 4, 8)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.input_projection(inputs.transpose(1, 2))
        return self.blocks(output).transpose(1, 2)


class TransformerQEncoder(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.input_projection(inputs)
        length = inputs.shape[1]
        mask = torch.triu(
            torch.ones(length, length, device=inputs.device, dtype=torch.bool),
            diagonal=1,
        )
        return self.encoder(output, mask=mask)


class QualityModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        hidden_dim: int = 64,
        shared_head: bool = False,
        multitask: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.shared_head = shared_head
        self.multitask = multitask
        self.dropout = nn.Dropout(0.1)
        if shared_head:
            self.quality_head = nn.Linear(hidden_dim, 1)
        else:
            self.motion_head = nn.Linear(hidden_dim, 1)
            self.geometry_head = nn.Linear(hidden_dim, 1)
        if multitask:
            self.type_head = nn.Linear(hidden_dim, 8)
            self.severity_head = nn.Linear(hidden_dim, 4)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor | dict]:
        encoded = self.dropout(self.encoder(inputs))
        aux: dict[str, torch.Tensor] = {}
        if self.shared_head:
            shared = torch.sigmoid(self.quality_head(encoded).squeeze(-1))
            q_motion = q_geometry = shared
            aux["q_shared"] = shared
        else:
            q_motion = torch.sigmoid(self.motion_head(encoded).squeeze(-1))
            q_geometry = torch.sigmoid(
                self.geometry_head(encoded).squeeze(-1)
            )
        if self.multitask:
            pooled = encoded.mean(dim=1)
            aux["type_logits"] = self.type_head(pooled)
            aux["severity_logits"] = self.severity_head(pooled)
        return {
            "q_motion": q_motion,
            "q_geometry": q_geometry,
            "aux": aux,
        }


@dataclass(frozen=True)
class ModelSpec:
    version: str
    backbone: str
    shared_head: bool
    multitask: bool


def build_q_model(
    version: str,
    input_dim: int,
    *,
    v6_backbone: str = "v1",
) -> QualityModel:
    if version not in VERSIONS:
        raise ValueError(f"Unknown Q version: {version}")
    backbone = v6_backbone if version == "v6" else version
    if backbone in {"v1", "v4", "v5"}:
        encoder = ConvGRUEncoder(input_dim)
    elif backbone == "v2":
        encoder = TCNEncoder(input_dim)
    elif backbone == "v3":
        encoder = TransformerQEncoder(input_dim)
    else:
        raise ValueError(f"Unsupported v6 backbone: {backbone}")
    return QualityModel(
        encoder,
        shared_head=version == "v4",
        multitask=version == "v5",
    )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
