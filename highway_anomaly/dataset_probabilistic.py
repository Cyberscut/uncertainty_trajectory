"""Track-disjoint datasets for probabilistic trajectory reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from trajectory_features import COLUMNS, calculate_features, iter_track_slices, load_track_table, smooth_tracks


class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray):
        self.sequences = np.asarray(sequences, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.sequences[index])


def split_track_ids(track_ids: list[str], val_ratio: float = 0.1, seed: int = 42) -> tuple[list[str], list[str]]:
    unique = np.asarray(sorted(set(track_ids)), dtype=object)
    if len(unique) < 2:
        raise ValueError("At least two tracks are required for a train/validation split.")
    rng = np.random.default_rng(seed)
    shuffled = unique[rng.permutation(len(unique))]
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    return sorted(shuffled[val_count:].tolist()), sorted(shuffled[:val_count].tolist())


def _build_windows(
    normalized_features: np.ndarray,
    df,
    selected_ids: set[str],
    seq_len: int,
    stride: int,
) -> np.ndarray:
    windows = []
    for track_id, indices in iter_track_slices(df):
        if track_id not in selected_ids or len(indices) < seq_len:
            continue
        track_features = normalized_features[indices]
        windows.extend(
            track_features[start : start + seq_len]
            for start in range(0, len(track_features) - seq_len + 1, stride)
        )
    if not windows:
        return np.empty((0, seq_len, normalized_features.shape[1]), dtype=np.float32)
    return np.asarray(windows, dtype=np.float32)


def prepare_train_val_datasets(
    data_path: str | Path,
    scaler_path: str | Path,
    split_path: str | Path,
    seq_len: int = 20,
    stride: int = 5,
    smooth_window: int = 5,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[SequenceDataset, SequenceDataset, StandardScaler, dict]:
    df = smooth_tracks(load_track_table(data_path), smooth_window)
    track_ids = df[COLUMNS.track].astype(str).unique().tolist()
    train_ids, val_ids = split_track_ids(track_ids, val_ratio=val_ratio, seed=seed)
    train_set = set(train_ids)
    val_set = set(val_ids)

    features = calculate_features(df)
    train_row_mask = df[COLUMNS.track].astype(str).isin(train_set).to_numpy()
    scaler = StandardScaler().fit(features[train_row_mask])
    normalized = scaler.transform(features).astype(np.float32)

    train_windows = _build_windows(normalized, df, train_set, seq_len, stride)
    val_windows = _build_windows(normalized, df, val_set, seq_len, stride)
    if len(train_windows) == 0 or len(val_windows) == 0:
        raise RuntimeError(
            f"Empty split after windowing: train={len(train_windows)}, val={len(val_windows)}"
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
        "stride": stride,
        "smooth_window": smooth_window,
        "train_track_count": len(train_ids),
        "val_track_count": len(val_ids),
        "train_window_count": len(train_windows),
        "val_window_count": len(val_windows),
        "train_track_ids": train_ids,
        "val_track_ids": val_ids,
    }
    split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    return SequenceDataset(train_windows), SequenceDataset(val_windows), scaler, split

