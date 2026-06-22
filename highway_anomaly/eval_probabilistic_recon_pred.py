"""Evaluate strict MSE-vs-Gaussian future-prediction ReconPred models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from config import Config
from model_probabilistic_recon_pred import (
    DeterministicFutureReconPred,
    GaussianFutureReconPred,
    gaussian_future_evidence,
)
from trajectory_features import (
    COLUMNS,
    FEATURE_NAMES,
    calculate_features,
    iter_track_slices,
    load_track_table,
    smooth_tracks,
)


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32))
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-6:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def build_model(cfg: Config, payload: dict):
    kwargs = {
        "input_dim": payload.get("input_dim", cfg.INPUT_DIM),
        "d_model": cfg.D_MODEL,
        "nhead": cfg.NHEAD,
        "num_layers": cfg.NUM_ENCODER_LAYERS,
        "dim_feedforward": cfg.DIM_FEEDFORWARD,
        "dropout": cfg.DROPOUT,
        "pred_len": payload["pred_len"],
    }
    if payload["mode"] == "future_mse_control":
        return DeterministicFutureReconPred(**kwargs)
    return GaussianFutureReconPred(**kwargs)


def aggregate_track_evidence(
    obj_len: int,
    starts: list[int],
    seq_len: int,
    pred_len: int,
    reconstruction: np.ndarray,
    future_evidence: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    sums = {
        "recon_mse": np.zeros(obj_len, dtype=np.float32),
        **{
            key: np.zeros(obj_len, dtype=np.float32)
            for key in future_evidence
        },
    }
    counts = {
        key: np.zeros(obj_len, dtype=np.float32) for key in sums
    }
    for index, start in enumerate(starts):
        past_end = start + seq_len
        future_end = past_end + pred_len
        sums["recon_mse"][start:past_end] += reconstruction[index]
        counts["recon_mse"][start:past_end] += 1
        for key, values in future_evidence.items():
            sums[key][past_end:future_end] += values[index]
            counts[key][past_end:future_end] += 1
    for key in sums:
        valid = counts[key] > 0
        counts[key][~valid] = 1
        sums[key] /= counts[key]
        if valid.any():
            sums[key][~valid] = float(sums[key][valid].min())
    return sums


def compute_video_scores(
    video_tracks: pd.DataFrame,
    num_frames: int,
    model,
    payload: dict,
    scaler,
    device: torch.device,
    stride: int,
    smooth_window: int,
    sigma: float,
    feature_weights: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    seq_len = int(payload["seq_len"])
    pred_len = int(payload["pred_len"])
    score_names = ["recon_mse", "pred_mu_mse"]
    if payload["mode"] == "future_gaussian":
        score_names.extend(
            ["pred_standardized", "pred_logvar", "pred_nll"]
        )
    frame_scores = {
        key: np.full(num_frames, -np.inf, dtype=np.float32)
        for key in score_names
    }
    frame_tracks = {
        key: np.full(num_frames, "", dtype=object) for key in score_names
    }
    if len(video_tracks) == 0:
        return (
            {key: np.zeros(num_frames, dtype=np.float32) for key in score_names},
            frame_tracks,
        )

    df = smooth_tracks(video_tracks, smooth_window)
    normalized = scaler.transform(calculate_features(df)).astype(np.float32)
    frames = df[COLUMNS.frame].to_numpy(dtype=int)
    total_len = seq_len + pred_len
    weight_tensor = torch.tensor(
        feature_weights, dtype=torch.float32, device=device
    )

    for track_id, indices in iter_track_slices(df):
        if len(indices) < total_len:
            continue
        track_features = normalized[indices]
        track_frames = frames[indices]
        starts = list(
            range(0, len(track_features) - total_len + 1, stride)
        )
        past = np.asarray(
            [
                track_features[start : start + seq_len]
                for start in starts
            ],
            dtype=np.float32,
        )
        future = np.asarray(
            [
                track_features[
                    start + seq_len : start + total_len
                ]
                for start in starts
            ],
            dtype=np.float32,
        )
        past_tensor = torch.from_numpy(past).to(device)
        future_tensor = torch.from_numpy(future).to(device)
        with torch.no_grad():
            if payload["mode"] == "future_mse_control":
                reconstruction, mean = model(past_tensor)
                evidence = {
                    "pred_mu_mse": (future_tensor - mean).pow(2)
                }
            else:
                reconstruction, mean, logvar = model(past_tensor)
                gaussian = gaussian_future_evidence(
                    future_tensor,
                    mean,
                    logvar,
                    float(payload.get("logvar_min", -6.0)),
                    float(payload.get("logvar_max", 4.0)),
                )
                evidence = {
                    "pred_mu_mse": gaussian["mu_mse"],
                    "pred_standardized": gaussian["standardized"],
                    "pred_logvar": gaussian["logvar"],
                    "pred_nll": gaussian["nll"],
                }
            recon = (
                (reconstruction - past_tensor).pow(2)
                * weight_tensor
            ).mean(dim=2)
            reduced = {
                key: (value * weight_tensor).mean(dim=2)
                for key, value in evidence.items()
            }
        curves = aggregate_track_evidence(
            len(track_features),
            starts,
            seq_len,
            pred_len,
            recon.cpu().numpy(),
            {key: value.cpu().numpy() for key, value in reduced.items()},
        )
        if sigma > 0:
            curves = {
                key: scipy.ndimage.gaussian_filter1d(value, sigma=sigma)
                for key, value in curves.items()
            }
        for relative, frame_index in enumerate(track_frames):
            if not 0 <= frame_index < num_frames:
                continue
            for key, curve in curves.items():
                if curve[relative] > frame_scores[key][frame_index]:
                    frame_scores[key][frame_index] = curve[relative]
                    frame_tracks[key][frame_index] = track_id

    for key, values in frame_scores.items():
        valid = np.isfinite(values)
        fill = float(values[valid].min()) if valid.any() else 0.0
        values[~valid] = fill
    return frame_scores, frame_tracks


def metric_summary(df: pd.DataFrame, score_column: str) -> dict:
    gt = df["gt"].to_numpy(dtype=np.int32)
    score = df[score_column].to_numpy(dtype=np.float32)
    scene_auc, scene_ap = [], []
    scenes = df["video_name"].astype(str).str.split("_").str[0]
    for _, group in df.groupby(scenes):
        if group["gt"].nunique() < 2:
            continue
        scene_auc.append(roc_auc_score(group["gt"], group[score_column]))
        scene_ap.append(
            average_precision_score(group["gt"], group[score_column])
        )
    return {
        "micro_auc": float(roc_auc_score(gt, score)),
        "micro_ap": float(average_precision_score(gt, score)),
        "macro_auc": float(np.mean(scene_auc)),
        "macro_ap": float(np.mean(scene_ap)),
    }


def evaluate(args) -> None:
    backend = Path(__file__).resolve().parent
    root = backend.parent
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = backend / checkpoint
    scaler_path = Path(args.scaler)
    if not scaler_path.is_absolute():
        scaler_path = backend / scaler_path
    tracks_path = Path(args.tracks_csv)
    if not tracks_path.is_absolute():
        tracks_path = root / tracks_path
    output_csv = Path(args.output_csv)
    if not output_csv.is_absolute():
        output_csv = root / output_csv
    summary_json = Path(args.summary_json)
    if not summary_json.is_absolute():
        summary_json = root / summary_json

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    payload = torch.load(checkpoint, map_location=device)
    cfg = Config()
    model = build_model(cfg, payload).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    scaler = joblib.load(scaler_path)
    tracks = load_track_table(tracks_path)
    if args.feature_weights == "equal":
        feature_weights = np.ones(len(FEATURE_NAMES), dtype=np.float32)
    elif args.feature_weights == "legacy":
        feature_weights = np.asarray(
            [1, 1, 2, 2, 0.5, 0.5, 2, 2], dtype=np.float32
        )
    else:
        feature_weights = np.asarray(
            [float(x) for x in args.feature_weights.split(",")],
            dtype=np.float32,
        )
        if len(feature_weights) != len(FEATURE_NAMES):
            raise ValueError("feature_weights must contain eight values.")

    rows = []
    for mask_path in sorted(Path(args.mask_dir).glob("*.npy")):
        video_name = mask_path.stem
        gt = np.load(mask_path).astype(np.int32)
        video_tracks = tracks[
            tracks[COLUMNS.video].astype(str) == video_name
        ].copy()
        scores, track_ids = compute_video_scores(
            video_tracks,
            len(gt),
            model,
            payload,
            scaler,
            device,
            args.stride,
            args.smooth_window,
            args.sigma,
            feature_weights,
        )
        normalized = {key: normalize(value) for key, value in scores.items()}
        recon_weight = float(payload.get("recon_weight", 0.4))
        pred_weight = float(payload.get("pred_weight", 0.6))
        fused_sources = {"mu": "pred_mu_mse"}
        if payload["mode"] == "future_gaussian":
            fused_sources.update(
                {
                    "standardized": "pred_standardized",
                    "nll": "pred_nll",
                }
            )
        for suffix, prediction_key in fused_sources.items():
            key = f"fused_branch_norm_{suffix}"
            scores[key] = (
                recon_weight * normalized["recon_mse"]
                + pred_weight * normalized[prediction_key]
            )
            normalized[key] = scores[key]
            track_ids[key] = track_ids[prediction_key]
        for frame_index in range(len(gt)):
            row = {
                "video_name": video_name,
                "frame_index": frame_index,
                "gt": int(gt[frame_index]),
            }
            for key in scores:
                row[f"{key}_raw"] = float(scores[key][frame_index])
                row[f"{key}_video_norm"] = float(
                    normalized[key][frame_index]
                )
                row[f"{key}_track_id"] = track_ids[key][frame_index]
            rows.append(row)

    result = pd.DataFrame(rows)
    score_names = sorted(
        column.removesuffix("_raw")
        for column in result.columns
        if column.endswith("_raw")
    )
    summary = {
        "mode": payload["mode"],
        "checkpoint": str(checkpoint),
        "scaler": str(scaler_path),
        "settings": {
            "seq_len": payload["seq_len"],
            "pred_len": payload["pred_len"],
            "stride": args.stride,
            "smooth_window": args.smooth_window,
            "sigma": args.sigma,
            "feature_weights": args.feature_weights,
        },
        "scores": {},
    }
    for key in score_names:
        summary["scores"][key] = {
            "global": metric_summary(result, f"{key}_raw"),
            "video_normalized": metric_summary(
                result, f"{key}_video_norm"
            ),
        }
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate controlled future ReconPred experiment."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scaler", required=True)
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--feature_weights", default="equal")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--summary_json", required=True)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
