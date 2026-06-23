from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import QualityAuditConfig


QUALITY_LABELS = (
    "good",
    "jitter",
    "occlusion",
    "small_box",
    "boundary_truncation",
    "drift",
    "id_switch",
    "fragmentation",
    "interpolation_like",
    "uncertain",
)
LOW_QUALITY_LABELS = set(QUALITY_LABELS) - {"good", "uncertain"}


def _quantile(series: pd.Series, value: float) -> float:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(clean.quantile(value))


def learn_thresholds(reference: pd.DataFrame) -> dict[str, float]:
    """Fit quality thresholds without using anomaly scores or anomaly GT."""
    return {
        "confidence_low": _quantile(reference["score"], 0.10),
        "iou_low": _quantile(reference["consecutive_iou"], 0.10),
        "displacement_high": _quantile(reference["center_displacement"], 0.95),
        "displacement_extreme": _quantile(
            reference["center_displacement"], 0.99
        ),
        "center_residual_high": _quantile(
            reference["center_robust_residual"], 0.95
        ),
        "area_change_high": _quantile(reference["abs_dlog_area"], 0.95),
        "aspect_change_high": _quantile(reference["abs_dlog_aspect"], 0.95),
        "small_box": _quantile(reference["area_percentile_scene"], 0.10),
        "neighbor_overlap_high": _quantile(
            reference["max_neighbor_iou"], 0.95
        ),
        "boundary_truncation": 0.01,
        "gap": 1.0,
        "near_gap": 2.0,
    }


def label_row(row: pd.Series, threshold: dict[str, float]) -> tuple[str, list[str]]:
    flags: list[str] = []
    gap = max(float(row.frame_gap_before), float(row.frame_gap_after))
    near_gap = float(row.distance_to_gap) <= threshold["near_gap"]
    low_iou = float(row.consecutive_iou) <= threshold["iou_low"]
    high_disp = (
        float(row.center_displacement) >= threshold["displacement_high"]
    )
    extreme_disp = (
        float(row.center_displacement) >= threshold["displacement_extreme"]
    )
    high_overlap = (
        float(row.max_neighbor_iou) >= threshold["neighbor_overlap_high"]
        and float(row.max_neighbor_iou) > 0
    )
    low_conf = float(row.score) <= threshold["confidence_low"]
    center_residual = (
        float(row.center_robust_residual)
        >= threshold["center_residual_high"]
    )
    scale_unstable = (
        float(row.abs_dlog_area) >= threshold["area_change_high"]
        or float(row.abs_dlog_aspect) >= threshold["aspect_change_high"]
    )

    if bool(row.is_synthetic_interpolated):
        flags.append("interpolation_like")
    if gap > threshold["gap"] or near_gap:
        flags.append("fragmentation")
    if extreme_disp and low_iou and high_overlap:
        flags.append("id_switch")
    if low_conf and high_overlap:
        flags.append("occlusion")
    if float(row.boundary_truncation) > threshold["boundary_truncation"]:
        flags.append("boundary_truncation")
    if float(row.area_percentile_scene) <= threshold["small_box"]:
        flags.append("small_box")
    if high_disp and low_iou:
        flags.append("jitter")
    if center_residual and not extreme_disp:
        flags.append("drift")
    if scale_unstable:
        flags.append("jitter")

    flags = list(dict.fromkeys(flags))
    priority = (
        "id_switch",
        "fragmentation",
        "interpolation_like",
        "occlusion",
        "boundary_truncation",
        "jitter",
        "drift",
        "small_box",
    )
    primary = next((name for name in priority if name in flags), "good")
    return primary, flags


def auto_label_review(cfg: QualityAuditConfig) -> dict:
    manifest_path = cfg.output_dir / "review_manifest.csv"
    metrics_path = cfg.output_dir / "quality_metrics_track_evidence.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    metrics = pd.read_csv(metrics_path)

    # Thresholds use all available bbox observations and never anomaly scores.
    threshold = learn_thresholds(metrics)
    winners = (
        metrics[metrics["is_frame_max_track"]]
        .sort_values("fused_score")
        .drop_duplicates(["video_name", "frame_index"], keep="last")
    )
    quality_columns = [
        "video_name",
        "frame_index",
        "track_id",
        "score",
        "frame_gap_before",
        "frame_gap_after",
        "distance_to_gap",
        "is_synthetic_interpolated",
        "consecutive_iou",
        "center_displacement",
        "center_robust_residual",
        "abs_dlog_area",
        "abs_dlog_aspect",
        "area_percentile_scene",
        "boundary_truncation",
        "max_neighbor_iou",
    ]
    audit = manifest.drop(
        columns=[
            column
            for column in quality_columns
            if column in manifest.columns
            and column not in {"video_name", "frame_index"}
        ],
        errors="ignore",
    ).merge(
        winners[quality_columns],
        on=["video_name", "frame_index"],
        how="left",
        validate="one_to_one",
    )
    labels, flags = [], []
    for _, row in audit.iterrows():
        label, row_flags = label_row(row, threshold)
        labels.append(label)
        flags.append("|".join(row_flags))
    audit["auto_quality_label"] = labels
    audit["auto_quality_flags"] = flags
    audit["auto_quality_evidence_count"] = audit["auto_quality_flags"].map(
        lambda value: 0 if not value else len(value.split("|"))
    )
    # A single weak heuristic is not sufficient evidence of bad observation
    # quality. Require corroboration from at least two independent signals.
    audit["auto_low_quality"] = audit["auto_quality_evidence_count"] >= 2
    audit["manual_label"] = ""
    audit["manual_notes"] = ""
    audit.to_csv(manifest_path, index=False)

    rates = (
        audit.groupby("sample_group")["auto_low_quality"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "low_quality_rate"})
        .to_dict("index")
    )
    high_rate = float(rates["high_score_normal"]["low_quality_rate"])
    random_rate = float(rates["random_normal"]["low_quality_rate"])
    prevalence_gap = high_rate - random_rate
    result = {
        "label_type": "automatic_bbox_rule_audit",
        "uses_anomaly_score_for_quality_label": False,
        "low_quality_decision": "at_least_two_independent_bbox_flags",
        "thresholds": threshold,
        "group_rates": rates,
        "high_vs_random_normal_prevalence_gap": prevalence_gap,
        "automatic_bbox_gate_passed": bool(prevalence_gap >= 0.20),
        "warning": (
            "These are deterministic proxy labels, not human annotations "
            "and not ground-truth bbox quality labels."
        ),
    }
    output_path = cfg.output_dir / "automatic_bbox_review_summary.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    auto_label_review(QualityAuditConfig())
