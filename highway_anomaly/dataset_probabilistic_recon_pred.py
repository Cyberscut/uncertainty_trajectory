"""Track-disjoint datasets for controlled future-prediction experiments."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from dataset_probabilistic import split_track_ids
from trajectory_features import (
    COLUMNS,
    calculate_features,
    iter_track_slices,
    load_track_table,
    smooth_tracks,
)


class FutureSequenceDataset(Dataset):
    def __init__(self, past: np.ndarray, future: np.ndarray):
        self.past = np.asarray(past, dtype=np.float32)
        self.future = np.asarray(future, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.past)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.past[index]),
            torch.from_numpy(self.future[index]),
        )


def _build_windows(
    features: np.ndarray,
    df,
    selected_ids: set[str],
    seq_len: int,
    pred_len: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    past, future = [], []
    total_len = seq_len + pred_len
    for track_id, indices in iter_track_slices(df):
        if track_id not in selected_ids or len(indices) < total_len:
            continue
        track = features[indices]
        for start in range(0, len(track) - total_len + 1, stride):
            past.append(track[start : start + seq_len])
            future.append(track[start + seq_len : start + total_len])
    feature_dim = features.shape[1]
    if not past:
        return (
            np.empty((0, seq_len, feature_dim), dtype=np.float32),
            np.empty((0, pred_len, feature_dim), dtype=np.float32),
        )
    return np.asarray(past, dtype=np.float32), np.asarray(
        future, dtype=np.float32
    )


def prepare_future_datasets(
    data_path: str | Path,
    scaler_path: str | Path,
    split_path: str | Path,
    seq_len: int,
    pred_len: int,
    stride: int,
    smooth_window: int,
    val_ratio: float,
    seed: int,
):
    df = smooth_tracks(load_track_table(data_path), smooth_window)
    track_ids = df[COLUMNS.track].astype(str).unique().tolist()
    train_ids, val_ids = split_track_ids(track_ids, val_ratio, seed)
    train_set, val_set = set(train_ids), set(val_ids)

    raw_features = calculate_features(df)
    train_rows = df[COLUMNS.track].astype(str).isin(train_set).to_numpy()
    scaler = StandardScaler().fit(raw_features[train_rows])
    normalized = scaler.transform(raw_features).astype(np.float32)

    train_past, train_future = _build_windows(
        normalized, df, train_set, seq_len, pred_len, stride
    )
    val_past, val_future = _build_windows(
        normalized, df, val_set, seq_len, pred_len, stride
    )
    if len(train_past) == 0 or len(val_past) == 0:
        raise RuntimeError(
            f"Empty future split: train={len(train_past)}, val={len(val_past)}"
        )

    scaler_path = Path(scaler_path)
    split_path = Path(split_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    split = {
        "seed": seed,
        "val_ratio": val_ratio,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "stride": stride,
        "smooth_window": smooth_window,
        "train_track_count": len(train_ids),
        "val_track_count": len(val_ids),
        "train_window_count": len(train_past),
        "val_window_count": len(val_past),
        "train_track_ids": train_ids,
        "val_track_ids": val_ids,
    }
    split_path.write_text(
        json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return (
        FutureSequenceDataset(train_past, train_future),
        FutureSequenceDataset(val_past, val_future),
        scaler,
        split,
    )
