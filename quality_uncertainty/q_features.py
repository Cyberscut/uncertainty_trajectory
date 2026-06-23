from __future__ import annotations

import numpy as np

from .quality_metrics import bbox_iou_center


Q_FEATURE_NAMES = (
    "detector_score",
    "log_area",
    "log_aspect",
    "norm_cx",
    "norm_cy",
    "norm_w",
    "norm_h",
    "consecutive_iou",
    "normalized_displacement",
    "abs_dlog_area",
    "abs_dlog_aspect",
    "center_robust_residual",
    "frame_gap",
    "track_age",
    "boundary_distance",
    "local_density",
)


def _rolling_median(values: np.ndarray, radius: int = 2) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float32)
    for index in range(len(values)):
        start, end = max(0, index - radius), min(len(values), index + radius + 1)
        result[index] = np.median(values[start:end])
    return result


def calculate_q_features(
    frames: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    ages: np.ndarray,
    local_density: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32)
    cx, cy = boxes[:, 0], boxes[:, 1]
    w = np.maximum(boxes[:, 2], 1e-4)
    h = np.maximum(boxes[:, 3], 1e-4)
    log_area = np.log(w * h)
    log_aspect = np.log(w / h)

    prev = np.arange(len(boxes)) - 1
    prev[0] = 0
    iou = bbox_iou_center(
        cx, cy, w, h, cx[prev], cy[prev], w[prev], h[prev]
    ).astype(np.float32)
    displacement = np.sqrt((cx - cx[prev]) ** 2 + (cy - cy[prev]) ** 2) / h
    dlog_area = np.abs(log_area - log_area[prev])
    dlog_aspect = np.abs(log_aspect - log_aspect[prev])
    med_x, med_y = _rolling_median(cx), _rolling_median(cy)
    center_residual = np.sqrt((cx - med_x) ** 2 + (cy - med_y) ** 2) / h
    gaps = np.diff(frames, prepend=frames[0]).astype(np.float32)
    gaps[0] = 1.0

    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    boundary_distance = np.minimum.reduce(
        (x1, y1, frame_width - x2, frame_height - y2)
    ) / np.maximum(h, 1e-4)
    features = np.column_stack(
        (
            np.clip(scores, 0, 1),
            log_area,
            log_aspect,
            cx / frame_width,
            cy / frame_height,
            w / frame_width,
            h / frame_height,
            iou,
            displacement,
            dlog_area,
            dlog_aspect,
            center_residual,
            np.log1p(np.maximum(gaps - 1, 0)),
            np.log1p(np.maximum(ages, 0)),
            boundary_distance,
            np.log1p(np.maximum(local_density, 0)),
        )
    ).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite Q input features")
    return features
