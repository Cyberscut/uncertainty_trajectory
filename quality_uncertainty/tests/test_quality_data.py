from __future__ import annotations

import numpy as np
import pandas as pd

from quality_uncertainty.data import (
    attach_gap_metadata,
    interpolate_short_gaps,
    split_at_gaps,
)
from quality_uncertainty.features import calculate_features
from quality_uncertainty.quality_metrics import bbox_iou_center


def sample_track():
    return pd.DataFrame(
        {
            "frame_index": [0, 1, 4, 5],
            "track_id": ["v_1"] * 4,
            "video_name": ["v"] * 4,
            "cx": [0.0, 1.0, 4.0, 5.0],
            "cy": [0.0] * 4,
            "w": [2.0] * 4,
            "h": [2.0] * 4,
            "score": [0.9] * 4,
            "is_synthetic_interpolated": [False] * 4,
            "synthetic_gap_length": [0] * 4,
            "distance_to_real_anchor": [0] * 4,
            "analysis_track_id": ["v_1"] * 4,
        }
    )


def test_gap_metadata_and_split():
    track = attach_gap_metadata(sample_track())
    assert track["frame_gap_before"].tolist() == [1, 1, 3, 1]
    split = split_at_gaps(track)
    assert split["analysis_track_id"].nunique() == 2


def test_short_gap_interpolation_marks_rows():
    interpolated = interpolate_short_gaps(sample_track(), max_gap=10)
    assert interpolated["frame_index"].tolist() == [0, 1, 2, 3, 4, 5]
    synthetic = interpolated[interpolated["is_synthetic_interpolated"]]
    assert synthetic["frame_index"].tolist() == [2, 3]
    assert synthetic["synthetic_gap_length"].tolist() == [2, 2]


def test_gap_aware_velocity_uses_real_dt():
    track = attach_gap_metadata(sample_track())
    legacy = calculate_features(track, gap_aware=False)
    aware = calculate_features(track, gap_aware=True)
    assert legacy[2, 0] == 1.5
    assert aware[2, 0] == 0.5


def test_bbox_iou_identity():
    value = bbox_iou_center(
        np.asarray([1.0]),
        np.asarray([1.0]),
        np.asarray([2.0]),
        np.asarray([2.0]),
        np.asarray([1.0]),
        np.asarray([1.0]),
        np.asarray([2.0]),
        np.asarray([2.0]),
    )
    np.testing.assert_allclose(value, [1.0])

