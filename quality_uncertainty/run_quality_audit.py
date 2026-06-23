from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .config import QualityAuditConfig
from .quality_metrics import add_quality_metrics


BADNESS = {
    "detector_confidence": ("score", -1.0),
    "small_box": ("area_percentile_scene", -1.0),
    "boundary_truncation": ("boundary_truncation", 1.0),
    "low_consecutive_iou": ("consecutive_iou", -1.0),
    "center_displacement": ("center_displacement", 1.0),
    "area_change": ("abs_dlog_area", 1.0),
    "aspect_change": ("abs_dlog_aspect", 1.0),
    "center_robust_residual": ("center_robust_residual", 1.0),
    "area_robust_residual": ("area_robust_residual", 1.0),
    "aspect_robust_residual": ("aspect_robust_residual", 1.0),
    "frame_gap": ("max_frame_gap", 1.0),
    "near_gap": ("near_gap_badness", 1.0),
    "young_track": ("young_track_badness", 1.0),
    "active_tracks": ("active_tracks", 1.0),
    "neighbor_overlap": ("max_neighbor_iou", 1.0),
}


def frame_sizes(frames_dir: Path, videos: list[str]) -> dict[str, tuple[int, int]]:
    sizes = {}
    for video in videos:
        images = sorted((frames_dir / video).glob("*"))
        if not images:
            raise FileNotFoundError(f"No frames for {video}")
        with Image.open(images[0]) as image:
            sizes[video] = image.size
    return sizes


def _safe_enrichment(worst: np.ndarray, best: np.ndarray) -> float:
    return float((worst.mean() + 1e-6) / (best.mean() + 1e-6))


def audit_metric(
    normal: pd.DataFrame, name: str, column: str, direction: float
) -> dict:
    values = normal[column].replace([np.inf, -np.inf], np.nan)
    valid = values.notna()
    subset = normal.loc[valid].copy()
    badness = direction * subset[column].to_numpy(dtype=float)
    score = subset["fused_score"].to_numpy(dtype=float)
    high = score >= np.quantile(score, 0.95)
    correlation = (
        float(spearmanr(badness, score).statistic)
        if np.std(badness) > 1e-10 and np.std(score) > 1e-10
        else float("nan")
    )
    try:
        bins = pd.qcut(badness, 5, labels=False, duplicates="drop")
        unique = np.unique(bins)
        best_mask = bins == unique.min()
        worst_mask = bins == unique.max()
        enrichment = _safe_enrichment(high[worst_mask], high[best_mask])
        quintiles = [
            {
                "bin": int(bin_id),
                "count": int(np.sum(bins == bin_id)),
                "mean_score": float(np.mean(score[bins == bin_id])),
                "high_score_rate": float(np.mean(high[bins == bin_id])),
            }
            for bin_id in unique
        ]
    except ValueError:
        enrichment, quintiles = float("nan"), []
    auc = (
        float(roc_auc_score(high.astype(int), badness))
        if len(np.unique(high)) == 2 and np.std(badness) > 1e-10
        else float("nan")
    )
    return {
        "metric": name,
        "source_column": column,
        "spearman_badness_vs_score": correlation,
        "worst_vs_best_high_score_enrichment": enrichment,
        "high_score_prediction_auc": auc,
        "quintiles": quintiles,
    }


def run_quality_audit(cfg: QualityAuditConfig) -> dict:
    track_path = cfg.output_dir / "track_evidence_legacy.csv"
    frame_path = cfg.output_dir / "frame_evidence_legacy.csv"
    if not track_path.exists() or not frame_path.exists():
        raise FileNotFoundError("Run export_track_evidence.py first")
    evidence = pd.read_csv(track_path)
    frames = pd.read_csv(frame_path)
    sizes = frame_sizes(
        cfg.frames_dir, sorted(evidence["video_name"].unique().tolist())
    )
    enriched = add_quality_metrics(evidence, sizes)
    enriched["max_frame_gap"] = (
        enriched[["frame_gap_before", "frame_gap_after"]].max(axis=1) - 1
    ).clip(lower=0)
    enriched["near_gap_badness"] = np.exp(
        -enriched["distance_to_gap"].clip(upper=999) / 3.0
    )
    enriched["young_track_badness"] = 1.0 / np.maximum(
        enriched["track_age"], 1
    )
    enriched = enriched.merge(
        frames[["video_name", "frame_index", "fused_score"]].rename(
            columns={"fused_score": "frame_fused_score"}
        ),
        on=["video_name", "frame_index"],
        how="left",
    )
    winners = enriched[enriched["is_frame_max_track"]].copy()
    winners["fused_score"] = winners["frame_fused_score"]
    normal = winners[winners["gt"] == 0].copy()
    metrics = [
        audit_metric(normal, name, column, direction)
        for name, (column, direction) in BADNESS.items()
    ]
    best_enrichment = max(
        (
            row["worst_vs_best_high_score_enrichment"]
            for row in metrics
            if np.isfinite(row["worst_vs_best_high_score_enrichment"])
        ),
        default=float("nan"),
    )
    auto_gate = bool(np.isfinite(best_enrichment) and best_enrichment >= 1.5)
    result = {
        "winner_normal_rows": len(normal),
        "automatic_metrics": metrics,
        "best_enrichment": best_enrichment,
        "automatic_gate_passed": auto_gate,
        "manual_gate_pending": True,
        "phase2_allowed": False,
        "note": (
            "Phase 2 remains blocked until the 200-clip manual audit shows "
            "a >=20 percentage-point quality prevalence gap."
        ),
    }
    enriched_path = cfg.output_dir / "quality_metrics_track_evidence.csv"
    enriched.to_csv(enriched_path, index=False)
    pd.DataFrame(
        [
            {key: value for key, value in row.items() if key != "quintiles"}
            for row in metrics
        ]
    ).to_csv(cfg.output_dir / "quality_metric_summary.csv", index=False)
    (cfg.output_dir / "quality_audit_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run_quality_audit(QualityAuditConfig())

