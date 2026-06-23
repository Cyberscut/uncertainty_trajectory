from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_NAMES = (
    "dx",
    "dy",
    "speed",
    "acceleration",
    "sin_theta",
    "cos_theta",
    "aspect_ratio",
    "area_change",
)
FEATURE_WEIGHTS = np.asarray(
    [1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0], dtype=np.float32
)


def smooth_tracks(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    out = df.sort_values(["analysis_track_id", "frame_index"]).copy()
    if window <= 1:
        return out.reset_index(drop=True)
    for column in ("cx", "cy", "w", "h"):
        out[column] = out.groupby("analysis_track_id", sort=False)[
            column
        ].transform(lambda x: x.rolling(window=window, min_periods=1).mean())
    return out.reset_index(drop=True)


def _diff(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    result = np.diff(values, prepend=values[0] if len(values) else 0.0)
    if len(result) > 1:
        result[1:][ids[1:] != ids[:-1]] = 0.0
    return result


def calculate_features(df: pd.DataFrame, gap_aware: bool = False) -> np.ndarray:
    ordered = df.sort_values(["analysis_track_id", "frame_index"])
    ids = ordered["analysis_track_id"].astype(str).to_numpy()
    frames = ordered["frame_index"].to_numpy(dtype=np.float32)
    x = ordered["cx"].to_numpy(dtype=np.float32)
    y = ordered["cy"].to_numpy(dtype=np.float32)
    w = np.clip(ordered["w"].to_numpy(dtype=np.float32), 1e-5, None)
    h = np.clip(ordered["h"].to_numpy(dtype=np.float32), 1e-5, None)

    dt = _diff(frames, ids)
    dt = np.where(dt <= 0, 1.0, dt)
    if not gap_aware:
        dt = np.ones_like(dt)

    dx = _diff(x, ids) / dt
    dy = _diff(y, ids) / dt
    norm_dx, norm_dy = dx / h, dy / h
    speed = np.sqrt(norm_dx**2 + norm_dy**2)
    acceleration = _diff(speed, ids) / dt
    angle = np.arctan2(dy, dx)
    sin_theta, cos_theta = np.sin(angle), np.cos(angle)
    aspect_ratio = w / h
    area = w * h
    area_change = (_diff(area, ids) / dt) / (area + 1e-5)
    features = np.column_stack(
        (
            norm_dx,
            norm_dy,
            speed,
            acceleration,
            sin_theta,
            cos_theta,
            aspect_ratio,
            area_change,
        )
    ).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite trajectory features")
    return features
