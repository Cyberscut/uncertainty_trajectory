from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .backend import load_backends, score_video_scale
from .config import QualityAuditConfig
from .data import load_tracks, prepare_strategy


def _macro(df: pd.DataFrame, score_col: str) -> tuple[float, float]:
    aucs, aps = [], []
    for _, group in df.groupby(df["video_name"].str.split("_").str[0]):
        if group["gt"].nunique() < 2:
            continue
        aucs.append(roc_auc_score(group["gt"], group[score_col]))
        aps.append(average_precision_score(group["gt"], group[score_col]))
    return float(np.mean(aucs)), float(np.mean(aps))


def _verify_legacy_reproduction(
    cfg: QualityAuditConfig, frame_df: pd.DataFrame
) -> dict:
    if not cfg.legacy_reference_csv.exists():
        raise FileNotFoundError(
            f"Legacy reference missing: {cfg.legacy_reference_csv}"
        )
    reference = pd.read_csv(cfg.legacy_reference_csv)
    expected = {
        "video_name",
        "frame_index",
        "human_recon_pred_v2c_score",
    }
    missing = expected - set(reference.columns)
    if missing:
        raise ValueError(f"Legacy reference columns missing: {sorted(missing)}")
    merged = frame_df.merge(
        reference[
            ["video_name", "frame_index", "human_recon_pred_v2c_score"]
        ],
        on=["video_name", "frame_index"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(frame_df) or len(merged) != len(reference):
        raise RuntimeError(
            "Legacy reproduction frame mapping differs from the reference."
        )
    difference = np.abs(
        merged["fused_score"].to_numpy(dtype=float)
        - merged["human_recon_pred_v2c_score"].to_numpy(dtype=float)
    )
    result = {
        "reference_frame_count": int(len(reference)),
        "max_abs_score_difference": float(difference.max()),
        "mean_abs_score_difference": float(difference.mean()),
        "passed": bool(np.all(difference <= 1e-5)),
    }
    if not result["passed"]:
        raise RuntimeError(
            "Legacy score reproduction failed: "
            f"max difference={result['max_abs_score_difference']:.6g}"
        )
    return result


def export_evidence(
    cfg: QualityAuditConfig,
    strategy: str = "legacy",
    write_track_csv: bool = True,
) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tracks = load_tracks(cfg.tracks_csv)
    backends = load_backends(cfg)
    frame_rows, track_rows = [], []
    for mask_path in sorted(cfg.mask_dir.glob("*.npy")):
        video = mask_path.stem
        gt = np.load(mask_path).astype(np.float32)
        video_df = tracks[tracks["video_name"] == video].copy()
        video_df = prepare_strategy(
            video_df, strategy, cfg.interpolation_max_gap
        )
        scale_evidence, scale_frames = {}, {}
        for seq_len, backend in backends.items():
            evidence, frames = score_video_scale(
                video_df,
                backend,
                len(gt),
                strategy,
                cfg.smooth_window,
                cfg.score_sigma,
            )
            scale_evidence[seq_len] = evidence
            scale_frames[seq_len] = frames

        frame_l20 = scale_frames[20]["norm_frame_score"]
        frame_l32 = scale_frames[32]["norm_frame_score"]
        fused_frame = cfg.l20_weight * frame_l20 + cfg.l32_weight * frame_l32
        for frame in range(len(gt)):
            frame_rows.append(
                {
                    "video_name": video,
                    "frame_index": frame,
                    "gt": float(gt[frame]),
                    "score_L20": float(frame_l20[frame]),
                    "score_L32": float(frame_l32[frame]),
                    "fused_score": float(fused_frame[frame]),
                    "max_track_L20": scale_frames[20]["max_track_id"][frame],
                    "max_track_L32": scale_frames[32]["max_track_id"][frame],
                }
            )

        if not write_track_csv:
            continue
        merged = None
        metadata = [
            "video_name",
            "frame_index",
            "track_id",
            "analysis_track_id",
            "cx",
            "cy",
            "w",
            "h",
            "score",
            "track_age",
            "track_length",
            "frame_gap_before",
            "frame_gap_after",
            "is_synthetic_interpolated",
            "synthetic_gap_length",
            "distance_to_real_anchor",
        ]
        for seq_len in (20, 32):
            evidence = scale_evidence[seq_len]
            if len(evidence) == 0:
                continue
            keep = evidence[metadata + [
                "scale_raw_score",
                "scale_score",
                "motion_error",
                "geometry_error",
            ]].copy()
            keep = keep.rename(
                columns={
                    "scale_raw_score": f"score_raw_L{seq_len}",
                    "scale_score": f"score_L{seq_len}",
                    "motion_error": f"motion_error_L{seq_len}",
                    "geometry_error": f"geometry_error_L{seq_len}",
                }
            )
            keys = ["video_name", "frame_index", "track_id", "analysis_track_id"]
            if merged is None:
                merged = keep
            else:
                merged = merged.merge(
                    keep[keys + [
                        f"score_raw_L{seq_len}",
                        f"score_L{seq_len}",
                        f"motion_error_L{seq_len}",
                        f"geometry_error_L{seq_len}",
                    ]],
                    on=keys,
                    how="outer",
                )
        if merged is not None:
            merged["score_L20"] = merged["score_L20"].fillna(0.0)
            merged["score_L32"] = merged["score_L32"].fillna(0.0)
            merged["fused_score"] = (
                cfg.l20_weight * merged["score_L20"]
                + cfg.l32_weight * merged["score_L32"]
            )
            merged["motion_error"] = (
                cfg.l20_weight * merged["motion_error_L20"].fillna(0.0)
                + cfg.l32_weight * merged["motion_error_L32"].fillna(0.0)
            )
            merged["geometry_error"] = (
                cfg.l20_weight * merged["geometry_error_L20"].fillna(0.0)
                + cfg.l32_weight * merged["geometry_error_L32"].fillna(0.0)
            )
            max_by_frame = merged.groupby("frame_index")["fused_score"].transform(
                "max"
            )
            merged["is_frame_max_track"] = np.isclose(
                merged["fused_score"], max_by_frame
            )
            merged["gt"] = merged["frame_index"].map(
                lambda frame: float(gt[int(frame)]) if 0 <= int(frame) < len(gt) else 0.0
            )
            track_rows.append(merged)

    frame_df = pd.DataFrame(frame_rows)
    micro_auc = float(roc_auc_score(frame_df["gt"], frame_df["fused_score"]))
    micro_ap = float(
        average_precision_score(frame_df["gt"], frame_df["fused_score"])
    )
    macro_auc, macro_ap = _macro(frame_df, "fused_score")
    summary = {
        "strategy": strategy,
        "micro_auc": micro_auc,
        "micro_ap": micro_ap,
        "macro_auc": macro_auc,
        "macro_ap": macro_ap,
        "frame_count": len(frame_df),
    }
    if strategy == "legacy":
        summary["legacy_reproduction"] = _verify_legacy_reproduction(
            cfg, frame_df
        )
    frame_path = cfg.output_dir / f"frame_evidence_{strategy}.csv"
    frame_df.to_csv(frame_path, index=False)
    summary["frame_csv"] = str(frame_path)
    if write_track_csv:
        track_df = pd.concat(track_rows, ignore_index=True)
        track_path = cfg.output_dir / f"track_evidence_{strategy}.csv"
        track_df.to_csv(track_path, index=False)
        summary["track_csv"] = str(track_path)
    summary_path = cfg.output_dir / f"evidence_summary_{strategy}.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        choices=(
            "legacy",
            "gap_aware",
            "split_at_gap",
            "synthetic_interpolation",
        ),
        default="legacy",
    )
    parser.add_argument("--no-track-csv", action="store_true")
    args = parser.parse_args()
    export_evidence(
        QualityAuditConfig(),
        strategy=args.strategy,
        write_track_csv=not args.no_track_csv,
    )
