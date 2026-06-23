from __future__ import annotations

import numpy as np
import pandas as pd


def bbox_iou_center(
    cx1, cy1, w1, h1, cx2, cy2, w2, h2
) -> np.ndarray:
    x11, y11 = cx1 - w1 / 2, cy1 - h1 / 2
    x12, y12 = cx1 + w1 / 2, cy1 + h1 / 2
    x21, y21 = cx2 - w2 / 2, cy2 - h2 / 2
    x22, y22 = cx2 + w2 / 2, cy2 + h2 / 2
    iw = np.maximum(0.0, np.minimum(x12, x22) - np.maximum(x11, x21))
    ih = np.maximum(0.0, np.minimum(y12, y22) - np.maximum(y11, y21))
    intersection = iw * ih
    union = w1 * h1 + w2 * h2 - intersection
    return intersection / np.maximum(union, 1e-6)


def _distance_to_gap(track: pd.DataFrame) -> np.ndarray:
    frames = track["frame_index"].to_numpy(dtype=int)
    gaps = np.where(np.diff(frames) > 1)[0]
    if len(gaps) == 0:
        return np.full(len(track), 999, dtype=int)
    boundaries = np.unique(np.concatenate((gaps, gaps + 1)))
    positions = np.arange(len(track))
    return np.min(np.abs(positions[:, None] - boundaries[None, :]), axis=1)


def add_quality_metrics(
    evidence: pd.DataFrame, frame_sizes: dict[str, tuple[int, int]]
) -> pd.DataFrame:
    out = evidence.sort_values(
        ["video_name", "analysis_track_id", "frame_index"]
    ).reset_index(drop=True).copy()
    group_keys = [out["video_name"], out["analysis_track_id"]]
    group = out.groupby(["video_name", "analysis_track_id"], sort=False)
    prev = group[["cx", "cy", "w", "h"]].shift(1)
    h = np.maximum(out["h"].to_numpy(float), 1e-5)
    out["consecutive_iou"] = bbox_iou_center(
        out["cx"].to_numpy(float),
        out["cy"].to_numpy(float),
        out["w"].to_numpy(float),
        out["h"].to_numpy(float),
        prev["cx"].fillna(out["cx"]).to_numpy(float),
        prev["cy"].fillna(out["cy"]).to_numpy(float),
        prev["w"].fillna(out["w"]).to_numpy(float),
        prev["h"].fillna(out["h"]).to_numpy(float),
    )
    out["center_displacement"] = np.sqrt(
        (out["cx"] - prev["cx"].fillna(out["cx"])) ** 2
        + (out["cy"] - prev["cy"].fillna(out["cy"])) ** 2
    ) / h
    log_w = np.log(np.maximum(out["w"], 1e-5))
    log_h = np.log(np.maximum(out["h"], 1e-5))
    log_area = log_w + log_h
    log_aspect = log_w - log_h
    out["abs_dlog_area"] = (
        log_area - log_area.groupby(group_keys).shift(1)
    ).abs().fillna(0.0)
    out["abs_dlog_aspect"] = (
        log_aspect - log_aspect.groupby(group_keys).shift(1)
    ).abs().fillna(0.0)

    med_cx = group["cx"].transform(
        lambda x: x.rolling(5, center=True, min_periods=1).median()
    )
    med_cy = group["cy"].transform(
        lambda x: x.rolling(5, center=True, min_periods=1).median()
    )
    out["center_robust_residual"] = np.sqrt(
        (out["cx"] - med_cx) ** 2 + (out["cy"] - med_cy) ** 2
    ) / h
    med_area = log_area.groupby(group_keys).transform(
        lambda x: x.rolling(5, center=True, min_periods=1).median()
    )
    med_aspect = log_aspect.groupby(group_keys).transform(
        lambda x: x.rolling(5, center=True, min_periods=1).median()
    )
    out["area_robust_residual"] = (log_area - med_area).abs()
    out["aspect_robust_residual"] = (log_aspect - med_aspect).abs()
    out["bbox_area"] = out["w"] * out["h"]
    out["area_percentile_scene"] = out.groupby(
        out["video_name"].str.split("_").str[0]
    )["bbox_area"].rank(pct=True)
    out["distance_to_gap"] = 999
    for _, idx in group.groups.items():
        idx = np.asarray(list(idx), dtype=np.int64)
        out.loc[idx, "distance_to_gap"] = _distance_to_gap(
            out.loc[idx]
        )

    widths = out["video_name"].map(lambda v: frame_sizes[str(v)][0]).to_numpy()
    heights = out["video_name"].map(lambda v: frame_sizes[str(v)][1]).to_numpy()
    x1, y1 = out["cx"] - out["w"] / 2, out["cy"] - out["h"] / 2
    x2, y2 = out["cx"] + out["w"] / 2, out["cy"] + out["h"] / 2
    outside = (
        np.maximum(0, -x1)
        + np.maximum(0, -y1)
        + np.maximum(0, x2 - widths)
        + np.maximum(0, y2 - heights)
    )
    out["boundary_truncation"] = outside / np.maximum(
        out["w"] + out["h"], 1e-5
    )
    out["active_tracks"] = out.groupby(
        ["video_name", "frame_index"]
    )["track_id"].transform("nunique")

    max_overlap = np.zeros(len(out), dtype=np.float32)
    for _, idx in out.groupby(["video_name", "frame_index"]).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        if len(idx) < 2:
            continue
        rows = out.loc[idx]
        for local, global_idx in enumerate(idx):
            ious = bbox_iou_center(
                np.full(len(rows), rows.iloc[local]["cx"]),
                np.full(len(rows), rows.iloc[local]["cy"]),
                np.full(len(rows), rows.iloc[local]["w"]),
                np.full(len(rows), rows.iloc[local]["h"]),
                rows["cx"].to_numpy(),
                rows["cy"].to_numpy(),
                rows["w"].to_numpy(),
                rows["h"].to_numpy(),
            )
            ious[local] = 0.0
            max_overlap[global_idx] = float(np.max(ious))
    out["max_neighbor_iou"] = max_overlap
    return out
