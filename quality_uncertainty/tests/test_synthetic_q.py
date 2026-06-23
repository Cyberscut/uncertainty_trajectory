from __future__ import annotations

import numpy as np
import torch

from quality_uncertainty.q_features import (
    Q_FEATURE_NAMES,
    calculate_q_features,
)
from quality_uncertainty.synthetic_degradation import apply_degradation
from quality_uncertainty.train_q import quality_loss


def base_track(length: int = 20):
    frames = np.arange(length, dtype=np.int32)
    boxes = np.column_stack(
        (
            np.linspace(100, 120, length),
            np.full(length, 100),
            np.full(length, 30),
            np.full(length, 80),
        )
    ).astype(np.float32)
    scores = np.full(length, 0.9, dtype=np.float32)
    return frames, boxes, scores


def test_q_feature_dimension_and_finiteness():
    frames, boxes, scores = base_track()
    features = calculate_q_features(
        frames,
        boxes,
        scores,
        np.arange(1, 21),
        np.ones(20),
        856,
        480,
    )
    assert features.shape == (20, len(Q_FEATURE_NAMES))
    assert np.isfinite(features).all()


def test_severe_jitter_exceeds_mild_jitter():
    frames, boxes, scores = base_track()
    mild = apply_degradation(
        frames,
        boxes,
        scores,
        "center_jitter",
        1,
        np.random.default_rng(7),
    )
    severe = apply_degradation(
        frames,
        boxes,
        scores,
        "center_jitter",
        3,
        np.random.default_rng(7),
    )
    mild_error = np.mean(np.abs(mild.boxes[:, :2] - boxes[:, :2]))
    severe_error = np.mean(np.abs(severe.boxes[:, :2] - boxes[:, :2]))
    assert severe_error > mild_error


def test_rank_loss_prefers_descending_quality():
    severity = torch.arange(4)[None]
    mask = torch.ones(1, 2)
    good = torch.tensor([0.95, 0.75, 0.45, 0.15])[None, :, None, None]
    good = good.expand(1, 4, 5, 2)
    bad = torch.flip(good, dims=(1,))
    good_loss, _ = quality_loss(good, severity, mask)
    bad_loss, _ = quality_loss(bad, severity, mask)
    assert good_loss < bad_loss
