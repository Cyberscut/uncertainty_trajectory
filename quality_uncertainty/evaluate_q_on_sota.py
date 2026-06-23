from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import QualityAuditConfig


SOTA_SCORE = "human_recon_pred_v2c_score"


def apply_full_system_postprocess(
    frame_df: pd.DataFrame,
    score: np.ndarray,
    age_threshold: float = 12.0,
    count_threshold: float = 4.0,
    sigma: float = 5.0,
    prefix_length: int = 15,
) -> np.ndarray:
    result = np.asarray(score, dtype=np.float32).copy()
    age_factor = np.clip(
        frame_df["mean_track_age"].to_numpy(dtype=np.float32) / age_threshold,
        0,
        1,
    )
    count_factor = np.clip(
        frame_df["active_tracks"].to_numpy(dtype=np.float32) / count_threshold,
        0,
        1,
    )
    result *= age_factor * count_factor
    for _, indices in frame_df.groupby("video_name", sort=False).groups.items():
        indices = np.asarray(list(indices), dtype=np.int64)
        result[indices] = scipy.ndimage.gaussian_filter1d(
            result[indices], sigma=sigma
        )
    result[frame_df["frame_index"].to_numpy(dtype=int) < prefix_length] = 0
    return result


def metric_summary(frame_df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    gt = frame_df["gt"].to_numpy(dtype=int)
    aucs, aps = [], []
    scenes = frame_df["video_name"].str.split("_").str[0]
    for _, indices in frame_df.groupby(scenes).groups.items():
        indices = np.asarray(list(indices), dtype=np.int64)
        if np.unique(gt[indices]).size < 2:
            continue
        aucs.append(roc_auc_score(gt[indices], score[indices]))
        aps.append(average_precision_score(gt[indices], score[indices]))
    return {
        "micro_auc": float(roc_auc_score(gt, score)),
        "micro_ap": float(average_precision_score(gt, score)),
        "macro_auc": float(np.mean(aucs)),
        "macro_ap": float(np.mean(aps)),
    }


def quality_subgroup_metrics(
    frame_df: pd.DataFrame,
    score: np.ndarray,
    frame_quality: np.ndarray,
) -> dict[str, float]:
    gt = frame_df["gt"].to_numpy(dtype=int)
    low_quality = frame_quality < 0.5
    threshold = float(np.quantile(score[gt == 0], 0.95))
    detected = score >= threshold
    return {
        "low_quality_normal_fpr": float(
            detected[(gt == 0) & low_quality].mean()
        ),
        "low_quality_true_anomaly_recall": float(
            detected[(gt == 1) & low_quality].mean()
        ),
    }


def evaluate(cfg: QualityAuditConfig) -> dict:
    sota_path = (
        cfg.root
        / "outputs"
        / "fusion_dataset_scores_optabl_v2c_joint_gate_gaussian5_prefix15.csv"
    )
    q_path = cfg.output_dir / "q_calibrated_frame_scores.csv"
    q_track_path = cfg.output_dir / "q_calibrated_track_scores.csv"
    sota = pd.read_csv(sota_path)
    q = pd.read_csv(q_path)
    keys = ["video_name", "frame_index", "gt"]
    merged = sota.merge(
        q[
            keys
            + [
                "fused_score",
                "conditional_quantile",
                "conditional_safe_fusion_0.5",
            ]
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(sota) or len(merged) != len(q):
        raise RuntimeError("SOTA and Q frame mappings are inconsistent.")

    q_tracks = pd.read_csv(q_track_path)
    winners = (
        q_tracks.sort_values("fused_score")
        .drop_duplicates(["video_name", "frame_index"], keep="last")
        .copy()
    )
    winners["frame_quality"] = winners[["q_motion", "q_geometry"]].min(axis=1)
    frame_quality = (
        winners.set_index(["video_name", "frame_index"])["frame_quality"]
        .reindex(
            pd.MultiIndex.from_frame(merged[["video_name", "frame_index"]]),
            fill_value=1.0,
        )
        .to_numpy(dtype=np.float32)
    )

    original_sota = merged[SOTA_SCORE].to_numpy(dtype=np.float32)
    base = merged["fused_score"].to_numpy(dtype=np.float32)
    conditional = merged["conditional_quantile"].to_numpy(dtype=np.float32)
    safe_base = merged["conditional_safe_fusion_0.5"].to_numpy(dtype=np.float32)

    # Q is inserted before the exact SOTA stabilization pipeline.
    q_before_post = apply_full_system_postprocess(merged, safe_base)
    conditional_post = apply_full_system_postprocess(merged, conditional)
    base_post_reproduced = apply_full_system_postprocess(merged, base)

    # Q is inserted after the SOTA pipeline as a plug-in evidence branch.
    q_after_post = 0.5 * original_sota + 0.5 * conditional_post

    max_difference = float(
        np.max(np.abs(base_post_reproduced - original_sota))
    )
    if max_difference > 1e-5:
        raise RuntimeError(
            f"Failed to reproduce 0.85 SOTA postprocess: {max_difference}"
        )

    variants = {
        "sota_original": original_sota,
        "sota_reproduced": base_post_reproduced,
        "q_before_sota_postprocess": q_before_post,
        "q_after_sota_postprocess": q_after_post,
    }
    results = {
        name: {
            **metric_summary(merged, score),
            **quality_subgroup_metrics(merged, score, frame_quality),
        }
        for name, score in variants.items()
    }
    output = merged[keys].copy()
    for name, score in variants.items():
        output[name] = score
    output_path = cfg.output_dir / "q_on_sota_frame_scores.csv"
    output.to_csv(output_path, index=False)
    summary = {
        "sota_source": str(sota_path),
        "sota_reproduction_max_abs_difference": max_difference,
        "fixed_fusion_weight": 0.5,
        "results": results,
        "output_csv": str(output_path),
    }
    (cfg.output_dir / "q_on_sota_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    evaluate(QualityAuditConfig())
