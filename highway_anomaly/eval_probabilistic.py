"""Evaluate MSE and probabilistic trajectory AEs with a shared scoring path."""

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
from model import TrajectoryTransformerAE
from model_probabilistic import ProbabilisticTrajectoryAE, gaussian_nll_evidence
from trajectory_features import (
    COLUMNS,
    FEATURE_NAMES,
    calculate_features,
    iter_track_slices,
    load_track_table,
    smooth_tracks,
)


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32))
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low <= 1e-6:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def build_probabilistic_model(cfg: Config) -> ProbabilisticTrajectoryAE:
    return ProbabilisticTrajectoryAE(
        input_dim=cfg.INPUT_DIM,
        d_model=cfg.D_MODEL,
        nhead=cfg.NHEAD,
        num_layers=cfg.NUM_ENCODER_LAYERS,
        dim_feedforward=cfg.DIM_FEEDFORWARD,
        dropout=cfg.DROPOUT,
    )


def load_model(checkpoint_path: Path, cfg: Config, device: torch.device):
    payload = torch.load(checkpoint_path, map_location=device)
    if isinstance(payload, dict) and "model_state" in payload:
        mode = payload.get("mode", "mse")
        state = payload["model_state"]
        logvar_min = float(payload.get("logvar_min", -6.0))
        logvar_max = float(payload.get("logvar_max", 4.0))
    else:
        mode = "mse"
        state = payload
        logvar_min, logvar_max = -6.0, 4.0

    if mode == "mse":
        model = TrajectoryTransformerAE(cfg)
    else:
        model = build_probabilistic_model(cfg)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, mode, logvar_min, logvar_max


def score_windows(model, mode, windows, device, logvar_min, logvar_max):
    tensor = torch.from_numpy(np.asarray(windows, dtype=np.float32)).to(device)
    with torch.no_grad():
        if mode == "mse":
            mean = model(tensor)
            evidence = (tensor - mean).pow(2)
        else:
            mean, logvar = model(tensor)
            evidence, _ = gaussian_nll_evidence(
                tensor, mean, logvar, logvar_min, logvar_max
            )
    return evidence.cpu().numpy()


def build_video_scores(
    video_tracks: pd.DataFrame,
    num_frames: int,
    model,
    mode: str,
    scaler,
    device: torch.device,
    seq_len: int,
    stride: int,
    smooth_window: int,
    score_sigma: float,
    logvar_min: float,
    logvar_max: float,
):
    raw_frame = np.full(num_frames, -np.inf, dtype=np.float32)
    smooth_frame = np.full(num_frames, -np.inf, dtype=np.float32)
    raw_track = np.full(num_frames, "", dtype=object)
    smooth_track = np.full(num_frames, "", dtype=object)
    raw_evidence = np.zeros((num_frames, len(FEATURE_NAMES)), dtype=np.float32)

    if len(video_tracks) == 0:
        return (
            np.zeros(num_frames, dtype=np.float32),
            np.zeros(num_frames, dtype=np.float32),
            raw_track,
            smooth_track,
            raw_evidence,
        )

    df = smooth_tracks(video_tracks, smooth_window)
    normalized = scaler.transform(calculate_features(df)).astype(np.float32)
    frames = df[COLUMNS.frame].to_numpy(dtype=int)

    for track_id, indices in iter_track_slices(df):
        if len(indices) < seq_len:
            continue
        track_features = normalized[indices]
        track_frames = frames[indices]
        starts = list(range(0, len(track_features) - seq_len + 1, stride))
        windows = [track_features[start : start + seq_len] for start in starts]
        if not windows:
            continue
        window_evidence = score_windows(
            model, mode, windows, device, logvar_min, logvar_max
        )
        curve_sum = np.zeros((len(track_features), len(FEATURE_NAMES)), dtype=np.float32)
        curve_count = np.zeros(len(track_features), dtype=np.float32)
        for batch_index, start in enumerate(starts):
            curve_sum[start : start + seq_len] += window_evidence[batch_index]
            curve_count[start : start + seq_len] += 1.0
        curve_count[curve_count == 0] = 1.0
        feature_curve = curve_sum / curve_count[:, None]
        score_curve = np.mean(feature_curve, axis=1)
        smoothed_curve = (
            scipy.ndimage.gaussian_filter1d(score_curve, sigma=score_sigma)
            if score_sigma > 0
            else score_curve.copy()
        )

        for relative, frame_index in enumerate(track_frames):
            if not 0 <= frame_index < num_frames:
                continue
            if score_curve[relative] > raw_frame[frame_index]:
                raw_frame[frame_index] = score_curve[relative]
                raw_track[frame_index] = track_id
                raw_evidence[frame_index] = feature_curve[relative]
            if smoothed_curve[relative] > smooth_frame[frame_index]:
                smooth_frame[frame_index] = smoothed_curve[relative]
                smooth_track[frame_index] = track_id

    raw_valid = np.isfinite(raw_frame)
    smooth_valid = np.isfinite(smooth_frame)
    raw_fill = float(np.min(raw_frame[raw_valid])) if np.any(raw_valid) else 0.0
    smooth_fill = float(np.min(smooth_frame[smooth_valid])) if np.any(smooth_valid) else 0.0
    raw_frame[~raw_valid] = raw_fill
    smooth_frame[~smooth_valid] = smooth_fill
    return raw_frame, smooth_frame, raw_track, smooth_track, raw_evidence


def metric_summary(rows: pd.DataFrame, score_column: str) -> dict:
    gt = rows["gt"].to_numpy(dtype=np.int32)
    score = rows[score_column].to_numpy(dtype=np.float32)
    micro_auc = float(roc_auc_score(gt, score))
    micro_ap = float(average_precision_score(gt, score))
    scene_auc, scene_ap = [], []
    scene_ids = rows["video_name"].astype(str).str.split("_").str[0]
    for _, group in rows.groupby(scene_ids):
        if group["gt"].nunique() < 2:
            continue
        scene_auc.append(roc_auc_score(group["gt"], group[score_column]))
        scene_ap.append(average_precision_score(group["gt"], group[score_column]))
    return {
        "micro_auc": micro_auc,
        "macro_auc": float(np.mean(scene_auc)) if scene_auc else None,
        "micro_ap": micro_ap,
        "macro_ap": float(np.mean(scene_ap)) if scene_ap else None,
    }


def evaluate(args) -> None:
    backend_root = Path(__file__).resolve().parent
    cfg = Config()
    cfg.SEQ_LEN = args.seq_len
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = backend_root / checkpoint_path
    scaler_path = Path(args.scaler)
    if not scaler_path.is_absolute():
        scaler_path = backend_root / scaler_path
    tracks_path = Path(args.tracks_csv)
    if not tracks_path.is_absolute():
        tracks_path = backend_root.parent / tracks_path
    mask_dir = Path(args.mask_dir)
    output_csv = Path(args.output_csv)
    if not output_csv.is_absolute():
        output_csv = backend_root.parent / output_csv
    summary_json = Path(args.summary_json)
    if not summary_json.is_absolute():
        summary_json = backend_root.parent / summary_json

    model, mode, logvar_min, logvar_max = load_model(checkpoint_path, cfg, device)
    scaler = joblib.load(scaler_path)
    tracks = load_track_table(tracks_path)
    all_rows = []
    for mask_path in sorted(mask_dir.glob("*.npy")):
        video_name = mask_path.stem
        gt = np.load(mask_path).astype(np.int32)
        video_tracks = tracks[tracks[COLUMNS.video].astype(str) == video_name].copy()
        raw, smooth, raw_ids, smooth_ids, evidence = build_video_scores(
            video_tracks=video_tracks,
            num_frames=len(gt),
            model=model,
            mode=mode,
            scaler=scaler,
            device=device,
            seq_len=args.seq_len,
            stride=args.stride,
            smooth_window=args.smooth_window,
            score_sigma=args.score_sigma,
            logvar_min=logvar_min,
            logvar_max=logvar_max,
        )
        raw_norm = minmax_normalize(raw)
        smooth_norm = minmax_normalize(smooth)
        for frame_index in range(len(gt)):
            feature_values = evidence[frame_index]
            top_indices = np.argsort(feature_values)[::-1][:3]
            row = {
                "video_name": video_name,
                "frame_index": frame_index,
                "gt": int(gt[frame_index]),
                "raw_score": float(raw[frame_index]),
                "raw_score_norm": float(raw_norm[frame_index]),
                "smooth_score": float(smooth[frame_index]),
                "smooth_score_norm": float(smooth_norm[frame_index]),
                "raw_max_track_id": raw_ids[frame_index],
                "smooth_max_track_id": smooth_ids[frame_index],
            }
            for dim, feature_name in enumerate(FEATURE_NAMES):
                row[f"evidence_{feature_name}"] = float(feature_values[dim])
            for rank, dim in enumerate(top_indices, start=1):
                row[f"top{rank}_feature"] = FEATURE_NAMES[dim]
                row[f"top{rank}_evidence"] = float(feature_values[dim])
            all_rows.append(row)

    if not all_rows:
        raise RuntimeError(f"No mask files were evaluated from {mask_dir}")
    result = pd.DataFrame(all_rows)
    summary = {
        "mode": mode,
        "checkpoint": str(checkpoint_path),
        "scaler": str(scaler_path),
        "raw": metric_summary(result, "raw_score_norm"),
        "legacy_smoothed": metric_summary(result, "smooth_score_norm"),
        "settings": {
            "seq_len": args.seq_len,
            "stride": args.stride,
            "smooth_window": args.smooth_window,
            "score_sigma": args.score_sigma,
            "feature_aggregation": "equal_mean",
        },
    }
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"frame_scores={output_csv}")
    print(f"summary={summary_json}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate probabilistic trajectory AE.")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/probabilistic/trajectory_ae_gaussian_warmstart.pth",
    )
    parser.add_argument(
        "--scaler",
        default="checkpoints/probabilistic/scaler_trajectory_ae_gaussian_warmstart.pkl",
    )
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--score_sigma", type=float, default=10.0)
    parser.add_argument(
        "--output_csv",
        default="outputs/probabilistic/gaussian_warmstart_frame_scores.csv",
    )
    parser.add_argument(
        "--summary_json",
        default="outputs/probabilistic/gaussian_warmstart_summary.json",
    )
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
