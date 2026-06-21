import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TrajectoryReconPredTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_dim = config.INPUT_DIM
        self.d_model = config.D_MODEL
        self.pred_len = getattr(config, "PRED_LEN", 5)

        self.embedding = nn.Linear(self.input_dim, self.d_model)
        self.pos_encoder = PositionalEncoding(self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=config.NHEAD,
            dim_feedforward=config.DIM_FEEDFORWARD,
            dropout=config.DROPOUT,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.NUM_ENCODER_LAYERS,
        )

        self.reconstruction_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, self.input_dim),
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.pred_len * self.input_dim),
        )

    def forward(self, src):
        x = self.embedding(src)
        x = self.pos_encoder(x)
        encoded = self.transformer_encoder(x)
        reconstruction = self.reconstruction_head(encoded)

        context = encoded[:, -1, :]
        prediction = self.prediction_head(context).view(
            src.size(0),
            self.pred_len,
            self.input_dim,
        )
        return reconstruction, prediction
