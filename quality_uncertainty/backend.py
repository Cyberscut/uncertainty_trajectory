from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.ndimage
import torch

from .config import QualityAuditConfig
from .features import FEATURE_WEIGHTS, calculate_features, smooth_tracks


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32))
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-6:
        return np.zeros_like(values)
    return (values - low) / (high - low)


@dataclass
class ScaleBackend:
    seq_len: int
    pred_len: int
    model: torch.nn.Module
    scaler: object
    device: torch.device


def load_backends(cfg: QualityAuditConfig) -> dict[int, ScaleBackend]:
    config_module = _load_module(cfg.project_root / "config.py", "quality_cfg")
    model_module = _load_module(
        cfg.project_root / "model_recon_pred.py", "quality_model"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backends = {}
    for seq_len, pred_len, model_name, scaler_name in cfg.scales:
        model_cfg = config_module.Config()
        model_cfg.SEQ_LEN = seq_len
        model_cfg.PRED_LEN = pred_len
        model = model_module.TrajectoryReconPredTransformer(model_cfg).to(device)
        model.load_state_dict(
            torch.load(
                cfg.project_root / "checkpoints" / model_name,
                map_location=device,
            )
        )
        model.eval()
        scaler = joblib.load(cfg.project_root / "checkpoints" / scaler_name)
        backends[seq_len] = ScaleBackend(
            seq_len, pred_len, model, scaler, device
        )
    return backends


def _aggregate_windows(
    length: int,
    starts: list[int],
    total_windows: np.ndarray,
    motion_windows: np.ndarray,
    geometry_windows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = np.zeros(length, dtype=np.float64)
    motion = np.zeros(length, dtype=np.float64)
    geometry = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.float64)
    for index, start in enumerate(starts):
        end = start + total_windows.shape[1]
        total[start:end] += total_windows[index]
        motion[start:end] += motion_windows[index]
        geometry[start:end] += geometry_windows[index]
        count[start:end] += 1
    valid = count > 0
    count[~valid] = 1
    return (
        (total / count).astype(np.float32),
        (motion / count).astype(np.float32),
        (geometry / count).astype(np.float32),
        valid,
    )


def score_video_scale(
    video_df: pd.DataFrame,
    backend: ScaleBackend,
    num_frames: int,
    strategy: str,
    smooth_window: int,
    score_sigma: float,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    if len(video_df) == 0:
        empty = {
            "raw_frame_score": np.zeros(num_frames, dtype=np.float32),
            "norm_frame_score": np.zeros(num_frames, dtype=np.float32),
            "max_track_id": np.full(num_frames, "", dtype=object),
        }
        return pd.DataFrame(), empty

    df = smooth_tracks(video_df, smooth_window)
    raw_features = calculate_features(df, gap_aware=strategy == "gap_aware")
    normalized = backend.scaler.transform(raw_features).astype(np.float32)
    weights = torch.from_numpy(FEATURE_WEIGHTS).to(backend.device)
    track_rows = []

    for analysis_id, indices in df.groupby(
        "analysis_track_id", sort=False
    ).indices.items():
        idx = np.asarray(indices, dtype=int)
        if len(idx) < backend.seq_len + backend.pred_len:
            continue
        features = normalized[idx]
        starts = list(
            range(
                0,
                len(idx) - backend.seq_len - backend.pred_len + 1,
                5,
            )
        )
        if not starts:
            continue
        past = np.asarray(
            [features[s : s + backend.seq_len] for s in starts],
            dtype=np.float32,
        )
        tensor = torch.from_numpy(past).to(backend.device)
        with torch.no_grad():
            reconstruction, _ = backend.model(tensor)
            weighted = (reconstruction - tensor).pow(2) * weights
            total_windows = weighted.mean(dim=2).cpu().numpy()
            motion_windows = weighted[:, :, :6].mean(dim=2).cpu().numpy()
            geometry_windows = weighted[:, :, 6:].mean(dim=2).cpu().numpy()
        total, motion, geometry, valid = _aggregate_windows(
            len(idx), starts, total_windows, motion_windows, geometry_windows
        )
        if score_sigma > 0:
            total = scipy.ndimage.gaussian_filter1d(total, sigma=score_sigma)
            motion = scipy.ndimage.gaussian_filter1d(motion, sigma=score_sigma)
            geometry = scipy.ndimage.gaussian_filter1d(
                geometry, sigma=score_sigma
            )
        rows = df.iloc[idx].copy()
        rows["scale_raw_score"] = total
        rows["motion_error"] = motion
        rows["geometry_error"] = geometry
        rows["scale_valid"] = valid
        rows["analysis_track_id"] = str(analysis_id)
        track_rows.append(rows)

    evidence = (
        pd.concat(track_rows, ignore_index=True)
        if track_rows
        else pd.DataFrame()
    )
    raw_frame = np.zeros(num_frames, dtype=np.float32)
    max_track = np.full(num_frames, "", dtype=object)
    if len(evidence):
        for row in evidence.itertuples():
            frame = int(row.frame_index)
            if (
                0 <= frame < num_frames
                and row.scale_raw_score > raw_frame[frame]
            ):
                raw_frame[frame] = float(row.scale_raw_score)
                max_track[frame] = str(row.track_id)
    norm_frame = normalize(raw_frame)
    low, high = float(raw_frame.min()), float(raw_frame.max())
    if len(evidence):
        if high - low > 1e-6:
            evidence["scale_score"] = (
                evidence["scale_raw_score"] - low
            ) / (high - low)
        else:
            evidence["scale_score"] = 0.0
    return evidence, {
        "raw_frame_score": raw_frame,
        "norm_frame_score": norm_frame,
        "max_track_id": max_track,
    }
