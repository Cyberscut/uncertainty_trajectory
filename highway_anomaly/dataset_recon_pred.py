import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def calculate_features(df):
    ids = df[1].astype(str).values
    x = df[2].values.astype(np.float32)
    y = df[3].values.astype(np.float32)
    w = df[4].values.astype(np.float32)
    h = df[5].values.astype(np.float32)

    h = np.where(h == 0, 1e-5, h)
    w = np.where(w == 0, 1e-5, w)
    id_change_mask = ids[1:] != ids[:-1]

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    dx[1:][id_change_mask] = 0
    dy[1:][id_change_mask] = 0

    norm_dx = dx / h
    norm_dy = dy / h
    speed = np.sqrt(norm_dx ** 2 + norm_dy ** 2)

    accel = np.diff(speed, prepend=speed[0])
    accel[1:][id_change_mask] = 0

    angle = np.arctan2(dy, dx)
    feat_sin = np.sin(angle)
    feat_cos = np.cos(angle)

    aspect_ratio = w / h
    area = w * h
    area_diff = np.diff(area, prepend=area[0])
    area_diff[1:][id_change_mask] = 0
    norm_area_change = area_diff / (area + 1e-5)

    return np.column_stack(
        (
            norm_dx,
            norm_dy,
            speed,
            accel,
            feat_sin,
            feat_cos,
            aspect_ratio,
            norm_area_change,
        )
    )


class TrajectoryReconPredDataset(Dataset):
    def __init__(self, file_path, config, scaler=None, mode="train"):
        self.seq_len = config.SEQ_LEN
        self.pred_len = getattr(config, "PRED_LEN", 5)
        self.stride = config.STRIDE
        self.past_sequences = []
        self.future_sequences = []

        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path, header=None).sort_values(by=[1, 0])
        features = calculate_features(df)

        scaler_path = getattr(config, "RECON_PRED_SCALER_PATH", config.SCALER_PATH)
        if mode == "train":
            self.scaler = StandardScaler()
            normalized_features = self.scaler.fit_transform(features)
            os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
            joblib.dump(self.scaler, scaler_path)
            print(f"Scaler saved to {scaler_path}")
        else:
            if scaler is None:
                raise ValueError("Scaler must be provided in test mode")
            self.scaler = scaler
            normalized_features = self.scaler.transform(features)

        ids = df[1].astype(str).values
        _, start_indices = np.unique(ids, return_index=True)
        end_indices = np.append(start_indices[1:], len(ids))

        min_len = self.seq_len + self.pred_len
        for start_idx, end_idx in zip(start_indices, end_indices):
            track_len = end_idx - start_idx
            if track_len < min_len:
                continue

            track_data = normalized_features[start_idx:end_idx]
            for j in range(0, track_len - min_len + 1, self.stride):
                self.past_sequences.append(track_data[j : j + self.seq_len])
                self.future_sequences.append(track_data[j + self.seq_len : j + min_len])

        self.past_sequences = np.asarray(self.past_sequences, dtype=np.float32)
        self.future_sequences = np.asarray(self.future_sequences, dtype=np.float32)
        print(
            f"Generated {len(self.past_sequences)} recon-pred sequences "
            f"(L={self.seq_len}, H={self.pred_len}, Dim={config.INPUT_DIM})."
        )

    def __len__(self):
        return len(self.past_sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.past_sequences[idx]),
            torch.tensor(self.future_sequences[idx]),
        )
