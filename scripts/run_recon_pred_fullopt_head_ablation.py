import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from sklearn.metrics import roc_auc_score


HEAD_VARIANTS = [
    ("prediction_only", 0.0, 1.0),
    ("reconstruction_only", 1.0, 0.0),
    ("reconstruction_prediction", 0.4, 0.6),
]


def load_module(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float32))
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax - vmin > 1e-6:
        return (values - vmin) / (vmax - vmin)
    return np.zeros_like(values)


def compute_macro(df: pd.DataFrame, score_col: str) -> float:
    scene_aucs = []
    scene_ids = df["video_name"].astype(str).str.split("_").str[0]
    for _, group in df.groupby(scene_ids):
        if group["gt"].nunique() > 1:
            scene_aucs.append(roc_auc_score(group["gt"], group[score_col]))
    return float(np.mean(scene_aucs))


def evaluate(df: pd.DataFrame, score_col: str) -> tuple[float, float]:
    return float(roc_auc_score(df["gt"], df[score_col])), compute_macro(df, score_col)


def percentile_or_zero(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), percentile))


def build_track_stats(tracks_df: pd.DataFrame) -> pd.DataFrame:
    if "video_name" not in tracks_df.columns:
        tracks_df = tracks_df.copy()
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]

    tracks_df = tracks_df.sort_values(["video_name", "track_id", "frame_index"]).copy()
    tracks_df["track_age"] = tracks_df.groupby(["video_name", "track_id"]).cumcount() + 1
    return (
        tracks_df.groupby(["video_name", "frame_index"])["track_age"]
        .agg(active_tracks="count", mean_track_age="mean")
        .reset_index()
    )


def apply_joint_gate(df: pd.DataFrame, score_col: str, age_threshold: float, count_threshold: float) -> pd.DataFrame:
    out = df.copy()
    age_factor = np.clip(out["mean_track_age"].to_numpy(dtype=np.float32) / age_threshold, 0.0, 1.0)
    count_factor = np.clip(out["active_tracks"].to_numpy(dtype=np.float32) / count_threshold, 0.0, 1.0)
    out[score_col] = out[score_col].to_numpy(dtype=np.float32) * age_factor * count_factor
    return out


def apply_gaussian(df: pd.DataFrame, score_col: str, sigma: float) -> pd.DataFrame:
    parts = []
    for _, group in df.groupby("video_name", sort=False):
        cur = group.copy()
        cur[score_col] = scipy.ndimage.gaussian_filter1d(cur[score_col].to_numpy(dtype=np.float32), sigma=sigma)
        parts.append(cur)
    return pd.concat(parts, ignore_index=True)


def apply_prefix(df: pd.DataFrame, score_col: str, prefix_len: int) -> pd.DataFrame:
    out = df.copy()
    if prefix_len > 0:
        out.loc[out["frame_index"] < prefix_len, score_col] = 0.0
    return out


def compute_scale_scores(
    video_tracks: pd.DataFrame,
    repo_root: Path,
    backend_root: Path,
    scale: tuple[int, int],
    model_name: str,
    scaler_name: str,
    num_frames: int,
    recon_weight: float,
    pred_weight: float,
    args: argparse.Namespace,
) -> np.ndarray:
    seq_len, pred_len = scale
    config_module = load_module(backend_root / "config.py", f"head_abl_config_{seq_len}_{pred_len}")
    model_module = load_module(backend_root / "model_recon_pred.py", f"head_abl_model_{seq_len}_{pred_len}")

    cfg = config_module.Config()
    cfg.SEQ_LEN = seq_len
    cfg.PRED_LEN = pred_len
    cfg.RECON_PRED_MODEL_PATH = str(Path(cfg.CHECKPOINT_DIR) / model_name)
    cfg.RECON_PRED_SCALER_PATH = str(Path(cfg.CHECKPOINT_DIR) / scaler_name)

    if len(video_tracks) == 0:
        return np.zeros(num_frames, dtype=np.float32)

    from fusion_eval import calculate_features_vectorized, smooth_trajectory_df

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    scaler = joblib.load(backend_root / cfg.RECON_PRED_SCALER_PATH)
    model = model_module.TrajectoryReconPredTransformer(cfg).to(device)
    model.load_state_dict(torch.load(backend_root / cfg.RECON_PRED_MODEL_PATH, map_location=device))
    model.eval()

    feature_weights = torch.tensor([1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0], device=device)
    min_len = seq_len + pred_len
    frame_scores = np.zeros(num_frames, dtype=np.float32)

    df = video_tracks.sort_values(by=["track_id", "frame_index"]).reset_index(drop=True)
    df = smooth_trajectory_df(df, window_size=args.smooth_window)
    norm_features = scaler.transform(calculate_features_vectorized(df))
    frames = df["frame_index"].values.astype(int)
    ids = df["track_id"].astype(str).values

    _, start_indices = np.unique(ids, return_index=True)
    end_indices = np.append(start_indices[1:], len(ids))
    track_curves = []

    for s_idx, e_idx in zip(start_indices, end_indices):
        if e_idx - s_idx < min_len:
            continue

        obj_feats = norm_features[s_idx:e_idx]
        obj_frames = frames[s_idx:e_idx]
        past_list = []
        future_list = []
        starts = []
        for j in range(0, len(obj_feats) - min_len + 1, cfg.STRIDE):
            past_list.append(obj_feats[j : j + seq_len])
            future_list.append(obj_feats[j + seq_len : j + min_len])
            starts.append(j)
        if not past_list:
            continue

        past_tensor = torch.tensor(np.asarray(past_list), dtype=torch.float32, device=device)
        future_tensor = torch.tensor(np.asarray(future_list), dtype=torch.float32, device=device)
        with torch.no_grad():
            reconstruction, prediction = model(past_tensor)
            recon_loss = torch.mean(((reconstruction - past_tensor) ** 2) * feature_weights, dim=2).cpu().numpy()
            pred_loss = torch.mean(((prediction - future_tensor) ** 2) * feature_weights, dim=2).cpu().numpy()

        recon_curve = np.zeros(len(obj_frames), dtype=np.float32)
        recon_count = np.zeros(len(obj_frames), dtype=np.float32)
        pred_curve = np.zeros(len(obj_frames), dtype=np.float32)
        pred_count = np.zeros(len(obj_frames), dtype=np.float32)
        window_scores = []

        for b_idx, start_rel in enumerate(starts):
            past_start = start_rel
            past_end = past_start + seq_len
            future_start = past_end
            future_end = future_start + pred_len

            recon_seq = recon_loss[b_idx]
            pred_seq = pred_loss[b_idx]
            recon_curve[past_start:past_end] += recon_seq
            recon_count[past_start:past_end] += 1.0
            pred_curve[future_start:future_end] += pred_seq
            pred_count[future_start:future_end] += 1.0
            window_scores.append(float(recon_weight * np.mean(recon_seq) + pred_weight * np.mean(pred_seq)))

        recon_count[recon_count == 0] = 1.0
        pred_count[pred_count == 0] = 1.0
        obj_curve = recon_weight * (recon_curve / recon_count) + pred_weight * (pred_curve / pred_count)
        if args.scale_sigma > 0:
            obj_curve = scipy.ndimage.gaussian_filter1d(obj_curve, sigma=args.scale_sigma)

        track_score = percentile_or_zero(window_scores, args.track_percentile)
        track_curves.append((obj_frames, obj_curve, track_score))

    for obj_frames, obj_curve, _track_score in track_curves:
        for k, frame_idx in enumerate(obj_frames):
            if 0 <= frame_idx < num_frames and obj_curve[k] > frame_scores[frame_idx]:
                frame_scores[frame_idx] = obj_curve[k]

    return frame_scores


def run_variant(
    variant_name: str,
    recon_weight: float,
    pred_weight: float,
    repo_root: Path,
    backend_root: Path,
    tracks_df: pd.DataFrame,
    track_stats: pd.DataFrame,
    gt_files: list[Path],
    args: argparse.Namespace,
) -> dict:
    rows = []
    for gt_path in gt_files:
        video_name = gt_path.stem
        gt = np.load(gt_path).astype(np.float32)
        video_tracks = tracks_df[tracks_df["video_name"] == video_name].copy()

        l20_raw = compute_scale_scores(
            video_tracks,
            repo_root,
            backend_root,
            (20, 5),
            args.l20_model_name,
            args.l20_scaler_name,
            len(gt),
            recon_weight,
            pred_weight,
            args,
        )
        l32_raw = compute_scale_scores(
            video_tracks,
            repo_root,
            backend_root,
            (32, 8),
            args.l32_model_name,
            args.l32_scaler_name,
            len(gt),
            recon_weight,
            pred_weight,
            args,
        )

        l20 = normalize(l20_raw)
        l32 = normalize(l32_raw)
        fused = args.l20_weight * l20 + args.l32_weight * l32

        for frame_idx in range(len(gt)):
            rows.append(
                {
                    "video_name": video_name,
                    "frame_index": frame_idx,
                    "gt": float(gt[frame_idx]),
                    "score_L20_H5": float(l20[frame_idx]),
                    "score_L32_H8": float(l32[frame_idx]),
                    "human_recon_pred_v2c_score": float(fused[frame_idx]),
                }
            )

    base_df = pd.DataFrame(rows)
    base_path = repo_root / f"outputs/fullopt_head_ablation_{variant_name}_v2c_base.csv"
    base_df.to_csv(base_path, index=False)

    score_col = "human_recon_pred_v2c_score"
    merged = base_df.merge(track_stats, on=["video_name", "frame_index"], how="left")
    merged["active_tracks"] = merged["active_tracks"].fillna(0).astype(np.float32)
    merged["mean_track_age"] = merged["mean_track_age"].fillna(0).astype(np.float32)

    gated = apply_joint_gate(merged, score_col, args.age_threshold, args.count_threshold)
    smoothed = apply_gaussian(gated, score_col, args.gaussian_sigma)
    final_df = apply_prefix(smoothed, score_col, args.prefix_len)

    final_path = repo_root / f"outputs/fullopt_head_ablation_{variant_name}_final.csv"
    final_df.to_csv(final_path, index=False)

    base_micro, base_macro = evaluate(base_df, score_col)
    final_micro, final_macro = evaluate(final_df, score_col)
    return {
        "method": variant_name,
        "recon_weight": recon_weight,
        "pred_weight": pred_weight,
        "base_v2c_micro_auc": base_micro,
        "base_v2c_macro_auc": base_macro,
        "final_micro_auc": final_micro,
        "final_macro_auc": final_macro,
        "base_csv": str(base_path.relative_to(repo_root)),
        "final_csv": str(final_path.relative_to(repo_root)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prediction/reconstruction head ablation under the full optimized V2c pipeline."
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--backend_root", default="highway_anomaly")
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--l32_epoch", type=int, default=40)
    parser.add_argument("--l20_model_name", default="transformer_recon_pred_v2_L20_H5_epoch040.pth")
    parser.add_argument("--l20_scaler_name", default="scaler_recon_pred_v2_L20_H5.pkl")
    parser.add_argument("--l32_model_name", default="")
    parser.add_argument("--l32_scaler_name", default="scaler_recon_pred_v2_L32_H8.pkl")
    parser.add_argument("--single_variant_name", default="")
    parser.add_argument("--single_recon_weight", type=float, default=None)
    parser.add_argument("--single_pred_weight", type=float, default=None)
    parser.add_argument("--l20_weight", type=float, default=0.3)
    parser.add_argument("--l32_weight", type=float, default=0.7)
    parser.add_argument("--age_threshold", type=float, default=12.0)
    parser.add_argument("--count_threshold", type=float, default=4.0)
    parser.add_argument("--gaussian_sigma", type=float, default=5.0)
    parser.add_argument("--prefix_len", type=int, default=15)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--scale_sigma", type=float, default=10.0)
    parser.add_argument("--track_percentile", type=float, default=80.0)
    parser.add_argument("--summary_csv", default="outputs/recon_pred_fullopt_head_ablation_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.l32_model_name:
        args.l32_model_name = f"transformer_recon_pred_v2_L32_H8_epoch{args.l32_epoch:03d}.pth"
    repo_root = Path(args.project_root).resolve()
    backend_root = repo_root / args.backend_root
    mask_dir = Path(args.mask_dir)

    require_path(repo_root / args.tracks_csv, "tracks csv")
    require_path(mask_dir, "mask dir")
    require_path(backend_root / "checkpoints" / args.l20_model_name, "L20 checkpoint")
    require_path(backend_root / "checkpoints" / args.l20_scaler_name, "L20 scaler")
    require_path(backend_root / "checkpoints" / args.l32_model_name, "L32 checkpoint")
    require_path(backend_root / "checkpoints" / args.l32_scaler_name, "L32 scaler")

    sys.path.insert(0, str(repo_root))
    tracks_df = pd.read_csv(repo_root / args.tracks_csv)
    if "video_name" not in tracks_df.columns:
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]
    track_stats = build_track_stats(tracks_df)
    gt_files = sorted(mask_dir.glob("*.npy"))
    if not gt_files:
        raise FileNotFoundError(f"No gt mask files found in {mask_dir}")

    if args.single_variant_name:
        if args.single_recon_weight is None or args.single_pred_weight is None:
            raise ValueError("--single_recon_weight and --single_pred_weight are required with --single_variant_name")
        variants = [(args.single_variant_name, args.single_recon_weight, args.single_pred_weight)]
    else:
        variants = HEAD_VARIANTS

    summary = []
    for variant_name, recon_weight, pred_weight in variants:
        print(f"Running full optimized head ablation: {variant_name}")
        summary.append(
            run_variant(
                variant_name,
                recon_weight,
                pred_weight,
                repo_root,
                backend_root,
                tracks_df,
                track_stats,
                gt_files,
                args,
            )
        )

    summary_path = repo_root / args.summary_csv
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\nFull Optimized Head Ablation Summary")
    print("method,recon_weight,pred_weight,base_micro,base_macro,final_micro,final_macro")
    for row in summary:
        print(
            f"{row['method']},{row['recon_weight']},{row['pred_weight']},"
            f"{row['base_v2c_micro_auc']:.4f},{row['base_v2c_macro_auc']:.4f},"
            f"{row['final_micro_auc']:.4f},{row['final_macro_auc']:.4f}"
        )
    print(f"\nSaved summary to: {summary_path}")


if __name__ == "__main__":
    main()
