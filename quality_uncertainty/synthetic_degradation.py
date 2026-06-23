from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEGRADATION_TYPES = (
    "center_jitter",
    "cumulative_drift",
    "scale_aspect_jitter",
    "missing_without_fill",
    "missing_interpolation",
    "fragmentation",
    "id_switch_splice",
    "mixed",
)
SEVERITY_NAMES = ("original", "mild", "medium", "severe")


@dataclass
class DegradedTrack:
    frames: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    ages: np.ndarray
    is_synthetic_interpolated: np.ndarray
    synthetic_gap_length: np.ndarray
    distance_to_real_anchor: np.ndarray


def branch_mask(degradation_type: str) -> np.ndarray:
    if degradation_type in {"center_jitter", "cumulative_drift"}:
        return np.asarray([1.0, 0.0], dtype=np.float32)
    if degradation_type == "scale_aspect_jitter":
        return np.asarray([0.0, 1.0], dtype=np.float32)
    return np.asarray([1.0, 1.0], dtype=np.float32)


def _copy(
    frames: np.ndarray, boxes: np.ndarray, scores: np.ndarray
) -> DegradedTrack:
    length = len(frames)
    return DegradedTrack(
        frames=frames.astype(np.int32).copy(),
        boxes=boxes.astype(np.float32).copy(),
        scores=scores.astype(np.float32).copy(),
        ages=np.arange(1, length + 1, dtype=np.float32),
        is_synthetic_interpolated=np.zeros(length, dtype=bool),
        synthetic_gap_length=np.zeros(length, dtype=np.int16),
        distance_to_real_anchor=np.zeros(length, dtype=np.int16),
    )


def apply_degradation(
    frames: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    degradation_type: str,
    severity: int,
    rng: np.random.Generator,
    donor_boxes: np.ndarray | None = None,
) -> DegradedTrack:
    result = _copy(frames, boxes, scores)
    if severity == 0:
        return result
    level = severity - 1
    height = np.maximum(result.boxes[:, 3], 1.0)
    length = len(result.frames)

    if degradation_type == "center_jitter":
        scale = (0.01, 0.03, 0.06)[level]
        result.boxes[:, :2] += rng.normal(
            0, height[:, None] * scale, size=(length, 2)
        )
    elif degradation_type == "cumulative_drift":
        scale = (0.05, 0.15, 0.30)[level]
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction) + 1e-6
        drift = (
            np.linspace(0, 1, length)[:, None]
            * direction[None]
            * float(np.median(height))
            * scale
        )
        result.boxes[:, :2] += drift
    elif degradation_type == "scale_aspect_jitter":
        std = (0.02, 0.06, 0.12)[level]
        noise = rng.normal(0, std, size=(length, 2))
        result.boxes[:, 2:] *= np.exp(noise)
    elif degradation_type in {"missing_without_fill", "fragmentation"}:
        gap = ((1, 2), (3, 5), (6, 10))[level]
        missing = int(rng.integers(gap[0], gap[1] + 1))
        pivot = int(rng.integers(3, max(4, length - missing - 2)))
        result.frames[pivot:] += missing
        result.synthetic_gap_length[pivot] = missing
        if degradation_type == "fragmentation":
            result.ages[pivot:] = np.arange(1, length - pivot + 1)
    elif degradation_type == "missing_interpolation":
        gap = ((1, 2), (3, 5), (6, 10))[level]
        missing = min(int(rng.integers(gap[0], gap[1] + 1)), length - 4)
        start = int(rng.integers(1, length - missing - 1))
        end = start + missing + 1
        left, right = result.boxes[start - 1].copy(), result.boxes[end - 1].copy()
        for index in range(start, end - 1):
            ratio = (index - start + 1) / (end - start)
            result.boxes[index] = (1 - ratio) * left + ratio * right
            result.is_synthetic_interpolated[index] = True
            result.synthetic_gap_length[index] = missing
            result.distance_to_real_anchor[index] = min(
                index - start + 1, end - 1 - index
            )
    elif degradation_type == "id_switch_splice":
        start = (length * (3 - severity)) // 6 + length // 3
        start = int(np.clip(start, length // 3, length - 2))
        if donor_boxes is None or len(donor_boxes) < length:
            offset = rng.normal(
                0, float(np.median(height)) * (0.3 + 0.3 * severity), size=2
            )
            result.boxes[start:, :2] += offset
        else:
            result.boxes[start:] = donor_boxes[:length][start:]
    elif degradation_type == "mixed":
        jitter = (0.01, 0.03, 0.06)[level]
        scale_std = (0.02, 0.06, 0.12)[level]
        result.boxes[:, :2] += rng.normal(
            0, height[:, None] * jitter, size=(length, 2)
        )
        result.boxes[:, 2:] *= np.exp(
            rng.normal(0, scale_std, size=(length, 2))
        )
    else:
        raise ValueError(f"Unknown degradation type: {degradation_type}")

    result.boxes[:, 2:] = np.maximum(result.boxes[:, 2:], 1.0)
    result.scores = np.clip(
        result.scores - severity * rng.uniform(0.0, 0.04, size=length), 0, 1
    )
    return result
