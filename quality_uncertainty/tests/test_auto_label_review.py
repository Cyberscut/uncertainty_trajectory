from __future__ import annotations

import pandas as pd

from quality_uncertainty.auto_label_review import label_row


THRESHOLDS = {
    "confidence_low": 0.2,
    "iou_low": 0.3,
    "displacement_high": 1.0,
    "displacement_extreme": 2.0,
    "center_residual_high": 0.5,
    "area_change_high": 0.4,
    "aspect_change_high": 0.4,
    "small_box": 0.1,
    "neighbor_overlap_high": 0.5,
    "boundary_truncation": 0.01,
    "gap": 1.0,
    "near_gap": 2.0,
}


def test_stable_bbox_is_good():
    row = pd.Series(
        {
            "frame_gap_before": 1,
            "frame_gap_after": 1,
            "distance_to_gap": 999,
            "is_synthetic_interpolated": False,
            "consecutive_iou": 0.9,
            "center_displacement": 0.1,
            "center_robust_residual": 0.1,
            "abs_dlog_area": 0.1,
            "abs_dlog_aspect": 0.1,
            "area_percentile_scene": 0.5,
            "boundary_truncation": 0.0,
            "max_neighbor_iou": 0.0,
            "score": 0.9,
        }
    )
    label, flags = label_row(row, THRESHOLDS)
    assert label == "good"
    assert flags == []


def test_extreme_jump_with_overlap_is_id_switch():
    row = pd.Series(
        {
            "frame_gap_before": 1,
            "frame_gap_after": 1,
            "distance_to_gap": 999,
            "is_synthetic_interpolated": False,
            "consecutive_iou": 0.0,
            "center_displacement": 3.0,
            "center_robust_residual": 1.0,
            "abs_dlog_area": 0.1,
            "abs_dlog_aspect": 0.1,
            "area_percentile_scene": 0.5,
            "boundary_truncation": 0.0,
            "max_neighbor_iou": 0.8,
            "score": 0.9,
        }
    )
    label, flags = label_row(row, THRESHOLDS)
    assert label == "id_switch"
    assert "jitter" in flags
