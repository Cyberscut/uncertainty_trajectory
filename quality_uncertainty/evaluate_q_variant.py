from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backend import load_backends, normalize
from .config import QualityAuditConfig
from .data import load_tracks
from .evaluate_q_calibration import (
    _frame_max,
    build_validation_evidence,
    conditional_evidence,
    fit_conditional_cdf,
)
from .evaluate_q_on_sota import (
    SOTA_SCORE,
    apply_full_system_postprocess,
    metric_summary,
    quality_subgroup_metrics,
)
from .generate_synthetic_q_data import (
    load_normal_training_tracks,
    split_videos,
)
from .q_features import calculate_q_features
from .q_variant_models import build_q_model
from .train_q_variant import variant_paths


def load_variant_model(checkpoint_path: Path, scaler_path: Path):
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_q_model(
        checkpoint["version"],
        checkpoint["input_dim"],
        v6_backbone=checkpoint.get("v6_backbone", "v1"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    scaler = np.load(scaler_path)
    return model, scaler["mean"], scaler["std"], device


@torch.no_grad()
def predict_quality(
    tracks: pd.DataFrame,
    cfg: QualityAuditConfig,
    model,
    mean: np.ndarray,
    std: np.ndarray,
    device,
) -> pd.DataFrame:
    data = tracks.sort_values(
        ["video_name", "track_id", "frame_index"]
    ).reset_index(drop=True).copy()
    data["local_density"] = data.groupby(["video_name", "frame_index"])[
        "track_id"
    ].transform("nunique")
    rows = []
    length = cfg.q_sequence_length
    for (video, track_id), track in data.groupby(
        ["video_name", "track_id"], sort=False
    ):
        track = track.reset_index(drop=True)
        count = len(track)
        if count < length:
            continue
        features = calculate_q_features(
            track["frame_index"].to_numpy(dtype=np.int32),
            track[["cx", "cy", "w", "h"]].to_numpy(dtype=np.float32),
            track["score"].to_numpy(dtype=np.float32),
            np.arange(1, count + 1, dtype=np.float32),
            track["local_density"].to_numpy(dtype=np.float32),
            cfg.frame_width,
            cfg.frame_height,
        )
        starts = list(range(0, count - length + 1, cfg.stride))
        if starts[-1] != count - length:
            starts.append(count - length)
        windows = np.asarray(
            [features[start : start + length] for start in starts],
            dtype=np.float32,
        )
        windows = (windows - mean) / std
        output = model(torch.from_numpy(windows).to(device))
        motion = output["q_motion"].cpu().numpy()
        geometry = output["q_geometry"].cpu().numpy()
        motion_sum = np.zeros(count, dtype=np.float32)
        geometry_sum = np.zeros(count, dtype=np.float32)
        counts = np.zeros(count, dtype=np.float32)
        for index, start in enumerate(starts):
            motion_sum[start : start + length] += motion[index]
            geometry_sum[start : start + length] += geometry[index]
            counts[start : start + length] += 1
        counts = np.maximum(counts, 1)
        rows.append(
            pd.DataFrame(
                {
                    "video_name": str(video),
                    "frame_index": track["frame_index"].to_numpy(dtype=int),
                    "track_id": str(track_id),
                    "q_motion": motion_sum / counts,
                    "q_geometry": geometry_sum / counts,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def evaluate_variant(
    cfg: QualityAuditConfig,
    version: str,
    seed: int,
) -> dict:
    checkpoint_dir, output_dir = variant_paths(cfg, version, seed)
    checkpoint_path = checkpoint_dir / "model.pth"
    scaler_path = checkpoint_dir / "feature_scaler.npz"
    model, mean, std, device = load_variant_model(
        checkpoint_path, scaler_path
    )

    backends = load_backends(cfg)
    validation_evidence, validation_tracks = build_validation_evidence(
        cfg, backends
    )
    validation_q = predict_quality(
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
    test_q = predict_quality(
        load_tracks(cfg.tracks_csv), cfg, model, mean, std, device
    )
    test = test_evidence.merge(
        test_q,
        on=["video_name", "frame_index", "track_id"],
        how="left",
    )
    test[["q_motion", "q_geometry"]] = test[
        ["q_motion", "q_geometry"]
    ].fillna(1.0)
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
    test["conditional"] = test[
        ["conditional_motion", "conditional_geometry"]
    ].max(axis=1)

    base_frames = pd.read_csv(cfg.output_dir / "frame_evidence_legacy.csv")
    conditional_frame = _frame_max(base_frames, test, "conditional")
    for _, indices in base_frames.groupby("video_name").groups.items():
        indices = np.asarray(list(indices), dtype=np.int64)
        conditional_frame[indices] = normalize(conditional_frame[indices])
    safe_base = (
        0.5 * base_frames["fused_score"].to_numpy(dtype=np.float32)
        + 0.5 * conditional_frame
    )

    sota_path = (
        cfg.root
        / "outputs"
        / "fusion_dataset_scores_optabl_v2c_joint_gate_gaussian5_prefix15.csv"
    )
    sota = pd.read_csv(sota_path)
    keys = ["video_name", "frame_index", "gt"]
    merged = sota.merge(
        base_frames[keys], on=keys, how="inner", validate="one_to_one"
    )
    final_score = apply_full_system_postprocess(merged, safe_base)
    original_score = merged[SOTA_SCORE].to_numpy(dtype=np.float32)
    reproduced = apply_full_system_postprocess(
        merged, base_frames["fused_score"].to_numpy(dtype=np.float32)
    )
    if np.max(np.abs(reproduced - original_score)) > 1e-5:
        raise RuntimeError("Failed to reproduce the full SOTA backend.")

    frozen_v1_tracks = pd.read_csv(
        cfg.output_dir / "q_calibrated_track_scores.csv"
    )
    winners = (
        frozen_v1_tracks.sort_values("fused_score")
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
    results = {
        "sota_original": {
            **metric_summary(merged, original_score),
            **quality_subgroup_metrics(
                merged, original_score, frame_quality
            ),
        },
        "sota_plus_q": {
            **metric_summary(merged, final_score),
            **quality_subgroup_metrics(merged, final_score, frame_quality),
        },
    }
    output = merged[keys].copy()
    output["sota_original"] = original_score
    output["conditional_q"] = conditional_frame
    output["sota_plus_q"] = final_score
    output.to_csv(output_dir / "frame_scores.csv", index=False)
    test[
        [
            "video_name",
            "frame_index",
            "track_id",
            "q_motion",
            "q_geometry",
            "conditional_motion",
            "conditional_geometry",
        ]
    ].to_csv(output_dir / "track_quality.csv", index=False)
    summary = {
        "version": version,
        "seed": seed,
        "validation_rows": len(validation),
        "subgroup_definition": "frozen_q_v1_quality_below_0.5",
        "results": results,
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
