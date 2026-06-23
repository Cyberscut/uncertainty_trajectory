from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .auto_label_review import label_row
from .backend import load_backends, normalize, score_video_scale
from .config import QualityAuditConfig
from .data import load_tracks, prepare_strategy
from .generate_synthetic_q_data import (
    load_normal_training_tracks,
    split_videos,
)
from .q_inference import load_q_model, predict_track_quality


def _merge_scale_evidence(scale_evidence: dict[int, pd.DataFrame]) -> pd.DataFrame:
    merged = None
    keys = ["video_name", "frame_index", "track_id", "analysis_track_id"]
    for length in (20, 32):
        evidence = scale_evidence[length]
        if evidence.empty:
            continue
        current = evidence[
            keys + ["motion_error", "geometry_error", "scale_score"]
        ].rename(
            columns={
                "motion_error": f"motion_error_L{length}",
                "geometry_error": f"geometry_error_L{length}",
                "scale_score": f"score_L{length}",
            }
        )
        merged = (
            current
            if merged is None
            else merged.merge(current, on=keys, how="outer")
        )
    if merged is None:
        return pd.DataFrame()
    for column in (
        "motion_error_L20",
        "motion_error_L32",
        "geometry_error_L20",
        "geometry_error_L32",
        "score_L20",
        "score_L32",
    ):
        if column not in merged:
            merged[column] = 0.0
        merged[column] = merged[column].fillna(0.0)
    merged["motion_error"] = (
        0.3 * merged["motion_error_L20"] + 0.7 * merged["motion_error_L32"]
    )
    merged["geometry_error"] = (
        0.3 * merged["geometry_error_L20"]
        + 0.7 * merged["geometry_error_L32"]
    )
    merged["baseline_track_score"] = (
        0.3 * merged["score_L20"] + 0.7 * merged["score_L32"]
    )
    return merged


def build_validation_evidence(
    cfg: QualityAuditConfig, backends
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = load_normal_training_tracks(cfg.train_tracks_txt).rename(
        columns={"detector_score": "score"}
    )
    _, val_videos = split_videos(train["video_name"].unique(), seed=42)
    raw = train[train["video_name"].isin(val_videos)][
        ["frame_index", "track_id", "video_name", "cx", "cy", "w", "h", "score"]
    ].copy()
    raw["analysis_track_id"] = raw["track_id"]
    all_evidence = []
    for video, video_df in raw.groupby("video_name", sort=False):
        prepared = prepare_strategy(video_df, "legacy")
        num_frames = int(video_df["frame_index"].max()) + 1
        scale_evidence = {}
        for length, backend in backends.items():
            evidence, _ = score_video_scale(
                prepared,
                backend,
                num_frames,
                "legacy",
                cfg.smooth_window,
                cfg.score_sigma,
            )
            scale_evidence[length] = evidence
        merged = _merge_scale_evidence(scale_evidence)
        if not merged.empty:
            all_evidence.append(merged)
    return pd.concat(all_evidence, ignore_index=True), raw


def fit_conditional_cdf(
    validation: pd.DataFrame, error_col: str, quality_col: str, bins: int = 10
) -> dict:
    quality = validation[quality_col].to_numpy(dtype=float)
    error = validation[error_col].to_numpy(dtype=float)
    edges = np.unique(np.quantile(quality, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.asarray([quality.min() - 1e-6, quality.max() + 1e-6])
    bin_ids = np.clip(np.digitize(quality, edges[1:-1]), 0, len(edges) - 2)
    values = {
        int(bin_id): np.sort(error[bin_ids == bin_id])
        for bin_id in range(len(edges) - 1)
    }
    return {"edges": edges, "values": values, "global": np.sort(error)}


def conditional_evidence(
    error: np.ndarray, quality: np.ndarray, calibration: dict
) -> np.ndarray:
    edges = calibration["edges"]
    bin_ids = np.clip(np.digitize(quality, edges[1:-1]), 0, len(edges) - 2)
    result = np.zeros(len(error), dtype=np.float32)
    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        reference = calibration["values"].get(int(bin_id))
        if reference is None or len(reference) < 100:
            reference = calibration["global"]
        rank = np.searchsorted(reference, error[mask], side="right")
        cdf = rank / (len(reference) + 1.0)
        result[mask] = -np.log(np.maximum(1.0 - cdf, 1e-6))
    return result


def _video_normalize_rows(rows: pd.DataFrame, column: str) -> pd.Series:
    return rows.groupby("video_name")[column].transform(
        lambda values: normalize(values.to_numpy(dtype=np.float32))
    )


def _frame_max(
    frame_reference: pd.DataFrame, tracks: pd.DataFrame, column: str
) -> np.ndarray:
    maximum = (
        tracks.groupby(["video_name", "frame_index"])[column]
        .max()
        .rename("value")
    )
    index = pd.MultiIndex.from_frame(
        frame_reference[["video_name", "frame_index"]]
    )
    return maximum.reindex(index, fill_value=0.0).to_numpy(dtype=np.float32)


def metrics(frame_df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    gt = frame_df["gt"].to_numpy(dtype=int)
    aucs, aps = [], []
    for _, index in frame_df.groupby(
        frame_df["video_name"].str.split("_").str[0]
    ).groups.items():
        index = np.asarray(list(index))
        if np.unique(gt[index]).size < 2:
            continue
        aucs.append(roc_auc_score(gt[index], score[index]))
        aps.append(average_precision_score(gt[index], score[index]))
    return {
        "micro_auc": float(roc_auc_score(gt, score)),
        "micro_ap": float(average_precision_score(gt, score)),
        "macro_auc": float(np.mean(aucs)),
        "macro_ap": float(np.mean(aps)),
    }


def subgroup_operating_metrics(
    frame_df: pd.DataFrame,
    score: np.ndarray,
    frame_quality: np.ndarray,
    quality_threshold: float = 0.5,
) -> dict[str, float]:
    gt = frame_df["gt"].to_numpy(dtype=int)
    normal_threshold = float(np.quantile(score[gt == 0], 0.95))
    low_quality = frame_quality < quality_threshold
    detected = score >= normal_threshold
    return {
        "normal_95pct_threshold": normal_threshold,
        "low_quality_frame_count": int(low_quality.sum()),
        "low_quality_normal_fpr": (
            float(detected[(gt == 0) & low_quality].mean())
            if np.any((gt == 0) & low_quality)
            else float("nan")
        ),
        "high_quality_normal_fpr": (
            float(detected[(gt == 0) & ~low_quality].mean())
            if np.any((gt == 0) & ~low_quality)
            else float("nan")
        ),
        "low_quality_true_anomaly_recall": (
            float(detected[(gt == 1) & low_quality].mean())
            if np.any((gt == 1) & low_quality)
            else float("nan")
        ),
        "high_quality_true_anomaly_recall": (
            float(detected[(gt == 1) & ~low_quality].mean())
            if np.any((gt == 1) & ~low_quality)
            else float("nan")
        ),
    }


def evaluate(cfg: QualityAuditConfig) -> dict:
    backends = load_backends(cfg)
    model, mean, std, device = load_q_model(cfg)

    validation_evidence, validation_tracks = build_validation_evidence(
        cfg, backends
    )
    validation_q = predict_track_quality(
        validation_tracks, cfg, model, mean, std, device
    )
    validation = validation_evidence.merge(
        validation_q,
        on=["video_name", "frame_index", "track_id"],
        how="inner",
    )
    motion_cdf = fit_conditional_cdf(
        validation, "motion_error", "q_motion"
    )
    geometry_cdf = fit_conditional_cdf(
        validation, "geometry_error", "q_geometry"
    )

    test_evidence = pd.read_csv(
        cfg.output_dir / "track_evidence_legacy.csv"
    )
    test_tracks = load_tracks(cfg.tracks_csv)
    test_q = predict_track_quality(
        test_tracks, cfg, model, mean, std, device
    )
    test = test_evidence.merge(
        test_q,
        on=["video_name", "frame_index", "track_id"],
        how="left",
    )
    test[["q_motion", "q_geometry"]] = test[
        ["q_motion", "q_geometry"]
    ].fillna(1.0)
    test["motion_norm"] = _video_normalize_rows(test, "motion_error")
    test["geometry_norm"] = _video_normalize_rows(test, "geometry_error")
    test["group_max_uncalibrated"] = test[
        ["motion_norm", "geometry_norm"]
    ].max(axis=1)

    for minimum in (0.25, 0.50, 0.75):
        q_motion = minimum + (1 - minimum) * test["q_motion"]
        q_geometry = minimum + (1 - minimum) * test["q_geometry"]
        test[f"lower_bound_{minimum:.2f}"] = np.maximum(
            test["motion_norm"] * q_motion,
            test["geometry_norm"] * q_geometry,
        )

    test["conditional_motion"] = conditional_evidence(
        test["motion_error"].to_numpy(dtype=float),
        test["q_motion"].to_numpy(dtype=float),
        motion_cdf,
    )
    test["conditional_geometry"] = conditional_evidence(
        test["geometry_error"].to_numpy(dtype=float),
        test["q_geometry"].to_numpy(dtype=float),
        geometry_cdf,
    )
    test["conditional_quantile"] = test[
        ["conditional_motion", "conditional_geometry"]
    ].max(axis=1)

    auto_summary = json.loads(
        (cfg.output_dir / "automatic_bbox_review_summary.json").read_text(
            encoding="utf-8"
        )
    )
    thresholds = auto_summary["thresholds"]
    quality_metrics = pd.read_csv(
        cfg.output_dir / "quality_metrics_track_evidence.csv"
    )
    rule_count = []
    for _, row in quality_metrics.iterrows():
        _, flags = label_row(row, thresholds)
        rule_count.append(len(flags))
    quality_metrics["rule_q"] = np.clip(
        1.0 - 0.25 * np.asarray(rule_count), 0.25, 1.0
    )
    test = test.merge(
        quality_metrics[
            ["video_name", "frame_index", "track_id", "rule_q"]
        ].drop_duplicates(["video_name", "frame_index", "track_id"]),
        on=["video_name", "frame_index", "track_id"],
        how="left",
    )
    test["rule_q"] = test["rule_q"].fillna(1.0)
    test["rule_calibrated"] = test["group_max_uncalibrated"] * test["rule_q"]

    frames = pd.read_csv(cfg.output_dir / "frame_evidence_legacy.csv")
    baseline_winners = (
        test.sort_values("fused_score")
        .drop_duplicates(["video_name", "frame_index"], keep="last")
        .copy()
    )
    baseline_winners["frame_quality"] = baseline_winners[
        ["q_motion", "q_geometry"]
    ].min(axis=1)
    frame_quality = (
        baseline_winners.set_index(["video_name", "frame_index"])[
            "frame_quality"
        ]
        .reindex(
            pd.MultiIndex.from_frame(frames[["video_name", "frame_index"]]),
            fill_value=1.0,
        )
        .to_numpy(dtype=np.float32)
    )
    score_columns = [
        "group_max_uncalibrated",
        "rule_calibrated",
        "lower_bound_0.25",
        "lower_bound_0.50",
        "lower_bound_0.75",
        "conditional_quantile",
    ]
    results = {
        "original_reconpred": {
            **metrics(
                frames, frames["fused_score"].to_numpy(dtype=np.float32)
            ),
            **subgroup_operating_metrics(
                frames,
                frames["fused_score"].to_numpy(dtype=np.float32),
                frame_quality,
            ),
        }
    }
    output_frames = frames.copy()
    for column in score_columns:
        frame_score = _frame_max(frames, test, column)
        normalized = np.zeros_like(frame_score)
        for _, index in frames.groupby("video_name").groups.items():
            index = np.asarray(list(index))
            normalized[index] = normalize(frame_score[index])
        output_frames[column] = normalized
        results[column] = {
            **metrics(frames, normalized),
            **subgroup_operating_metrics(
                frames, normalized, frame_quality
            ),
        }
    safe_fusion = (
        0.5 * output_frames["fused_score"].to_numpy(dtype=np.float32)
        + 0.5
        * output_frames["conditional_quantile"].to_numpy(dtype=np.float32)
    )
    output_frames["conditional_safe_fusion_0.5"] = safe_fusion
    results["conditional_safe_fusion_0.5"] = {
        **metrics(frames, safe_fusion),
        **subgroup_operating_metrics(frames, safe_fusion, frame_quality),
    }
    output_frames.to_csv(
        cfg.output_dir / "q_calibrated_frame_scores.csv", index=False
    )
    test.to_csv(cfg.output_dir / "q_calibrated_track_scores.csv", index=False)
    summary = {
        "validation_rows": len(validation),
        "test_track_rows": len(test),
        "q_device": str(device),
        "test_frame_quality_quantiles": {
            str(quantile): float(np.quantile(frame_quality, quantile))
            for quantile in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
        },
        "results": results,
    }
    (cfg.output_dir / "q_calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    evaluate(QualityAuditConfig())
