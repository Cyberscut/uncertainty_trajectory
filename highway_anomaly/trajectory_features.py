"""Shared trajectory preprocessing for probabilistic trajectory models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


@dataclass(frozen=True)
class TrackColumns:
    frame: str = "frame_index"
    track: str = "track_id"
    cx: str = "cx"
    cy: str = "cy"
    width: str = "w"
    height: str = "h"
    video: str = "video_name"


COLUMNS = TrackColumns()


def load_track_table(path: str | Path) -> pd.DataFrame:
    """Load either the legacy headerless track txt or the consolidated CSV."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        required = {COLUMNS.frame, COLUMNS.track, COLUMNS.cx, COLUMNS.cy, COLUMNS.width, COLUMNS.height}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        if COLUMNS.video not in df.columns:
            df[COLUMNS.video] = df[COLUMNS.track].astype(str).str.rsplit("_", n=1).str[0]
        return df

    raw = pd.read_csv(path, header=None)
    if raw.shape[1] < 6:
        raise ValueError(f"{path} must contain at least 6 columns, got {raw.shape[1]}")
    df = pd.DataFrame(
        {
            COLUMNS.frame: raw.iloc[:, 0].astype(int),
            COLUMNS.track: raw.iloc[:, 1].astype(str),
            COLUMNS.cx: raw.iloc[:, 2].astype(float),
            COLUMNS.cy: raw.iloc[:, 3].astype(float),
            COLUMNS.width: raw.iloc[:, 4].astype(float),
            COLUMNS.height: raw.iloc[:, 5].astype(float),
        }
    )
    df[COLUMNS.video] = df[COLUMNS.track].astype(str).str.rsplit("_", n=1).str[0]
    return df


def smooth_tracks(df: pd.DataFrame, window_size: int = 5) -> pd.DataFrame:
    """Apply the same causal rolling smoothing in training and evaluation."""
    out = df.sort_values([COLUMNS.track, COLUMNS.frame]).copy()
    if window_size <= 1:
        return out.reset_index(drop=True)
    for column in (COLUMNS.cx, COLUMNS.cy, COLUMNS.width, COLUMNS.height):
        out[column] = out.groupby(COLUMNS.track, sort=False)[column].transform(
            lambda values: values.rolling(window=window_size, min_periods=1).mean()
        )
    return out.reset_index(drop=True)


def calculate_features(df: pd.DataFrame) -> np.ndarray:
    """Calculate the canonical standardized-input 8D bbox trajectory features."""
    ordered = df.sort_values([COLUMNS.track, COLUMNS.frame]).reset_index(drop=True)
    ids = ordered[COLUMNS.track].astype(str).to_numpy()
    x = ordered[COLUMNS.cx].to_numpy(dtype=np.float32)
    y = ordered[COLUMNS.cy].to_numpy(dtype=np.float32)
    w = ordered[COLUMNS.width].to_numpy(dtype=np.float32)
    h = ordered[COLUMNS.height].to_numpy(dtype=np.float32)

    h = np.where(h == 0, 1e-5, h)
    w = np.where(w == 0, 1e-5, w)
    id_change = np.zeros(len(ids), dtype=bool)
    if len(ids) > 1:
        id_change[1:] = ids[1:] != ids[:-1]

    dx = np.diff(x, prepend=x[0] if len(x) else 0.0)
    dy = np.diff(y, prepend=y[0] if len(y) else 0.0)
    dx[id_change] = 0.0
    dy[id_change] = 0.0

    norm_dx = dx / h
    norm_dy = dy / h
    speed = np.sqrt(norm_dx**2 + norm_dy**2)
    acceleration = np.diff(speed, prepend=speed[0] if len(speed) else 0.0)
    acceleration[id_change] = 0.0

    angle = np.arctan2(dy, dx)
    sin_theta = np.sin(angle)
    cos_theta = np.cos(angle)

    aspect_ratio = w / h
    area = w * h
    area_diff = np.diff(area, prepend=area[0] if len(area) else 0.0)
    area_diff[id_change] = 0.0
    area_change = area_diff / (area + 1e-5)

    return np.column_stack(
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


def iter_track_slices(df: pd.DataFrame) -> Iterable[tuple[str, np.ndarray]]:
    ordered = df.sort_values([COLUMNS.track, COLUMNS.frame]).reset_index(drop=True)
    ids = ordered[COLUMNS.track].astype(str).to_numpy()
    if len(ids) == 0:
        return
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    for start, end in zip(starts, ends):
        yield ids[start], np.arange(start, end)

