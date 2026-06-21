import argparse
import importlib.util
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from sklearn.metrics import roc_auc_score


def load_module(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def smooth_trajectory_df(df: pd.DataFrame, window_size: int = 5) -> pd.DataFrame:
    df = df.copy()
    for col in ["cx", "cy", "w", "h"]:
        df[col] = df.groupby("track_id")[col].transform(
            lambda x: x.rolling(window=window_size, min_periods=1).mean()
        )
    return df


def calculate_features_vectorized(df: pd.DataFrame) -> np.ndarray:
    ids = df["track_id"].astype(str).values
    x = df["cx"].values.astype(np.float32)
    y = df["cy"].values.astype(np.float32)
    w = df["w"].values.astype(np.float32)
    h = df["h"].values.astype(np.float32)

    h = np.where(h == 0, 1e-5, h)
    w = np.where(w == 0, 1e-5, w)
    id_change_mask = ids[1:] != ids[:-1]

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    dx[1:][id_change_mask] = 0
    dy[1:][id_change_mask] = 0

    norm_dx = dx / h
    norm_dy = dy / h
    speed = np.sqrt(norm_dx ** 2 + norm_dy ** 2)

    accel = np.diff(speed, prepend=speed[0])
    accel[1:][id_change_mask] = 0

    angle = np.arctan2(dy, dx)
    feat_sin = np.sin(angle)
    feat_cos = np.cos(angle)

    aspect_ratio = w / h
    area = w * h
    area_diff = np.diff(area, prepend=area[0])
    area_diff[1:][id_change_mask] = 0
    norm_area_change = area_diff / (area + 1e-5)

    features = np.column_stack(
        (
            norm_dx,
            norm_dy,
            speed,
            accel,
            feat_sin,
            feat_cos,
            aspect_ratio,
            norm_area_change,
        )
    )
    return features


def derive_num_frames(
    gt_mask_path: Path | None,
    track_df: pd.DataFrame,
    region_df: pd.DataFrame,
) -> int:
    if gt_mask_path is not None and gt_mask_path.exists():
        return int(len(np.load(gt_mask_path)))

    max_track_frame = int(track_df["frame_index"].max()) if len(track_df) else -1
    max_region_frame = int(region_df["frame_index"].max()) if len(region_df) else -1
    return max(max_track_frame, max_region_frame) + 1


def compute_human_frame_scores(
    video_tracks: pd.DataFrame,
    project_root: Path,
    num_frames: int,
    sigma: float = 10.0,
    lifecycle_align: bool = False,
    lifecycle_track_quantile: float = 0.9,
) -> np.ndarray:
    config_module = load_module(project_root / "config.py", "backend_config")
    model_module = load_module(project_root / "model.py", "backend_model")
    cfg = config_module.Config()

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    scaler = joblib.load(project_root / cfg.SCALER_PATH)
    model = model_module.TrajectoryTransformerAE(cfg).to(device)
    model.load_state_dict(torch.load(project_root / cfg.MODEL_PATH, map_location=device))
    model.eval()

    feature_weights = torch.tensor([1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0]).to(device)
    video_frame_scores = np.zeros(num_frames, dtype=np.float32)

    if len(video_tracks) == 0:
        return video_frame_scores

    df = video_tracks.sort_values(by=["track_id", "frame_index"]).reset_index(drop=True)
    df = smooth_trajectory_df(df, window_size=5)
    features = calculate_features_vectorized(df)
    norm_features = scaler.transform(features)

    frames = df["frame_index"].values.astype(int)
    ids = df["track_id"].astype(str).values

    unique_ids, start_indices = np.unique(ids, return_index=True)
    end_indices = np.append(start_indices[1:], len(ids))

    track_score_curves = []

    for i in range(len(unique_ids)):
        s_idx, e_idx = start_indices[i], end_indices[i]
        if (e_idx - s_idx) < cfg.SEQ_LEN:
            continue

        obj_feats = norm_features[s_idx:e_idx]
        obj_frames = frames[s_idx:e_idx]

        input_list = []
        for j in range(0, len(obj_feats) - cfg.SEQ_LEN + 1, cfg.STRIDE):
            input_list.append(obj_feats[j : j + cfg.SEQ_LEN])

        if not input_list:
            continue

        input_tensor = torch.tensor(np.array(input_list), dtype=torch.float32).to(device)

        with torch.no_grad():
            recon = model(input_tensor)
            diff_sq = (recon - input_tensor) ** 2
            weighted_diff = diff_sq * feature_weights
            loss_per_frame = torch.mean(weighted_diff, dim=2).cpu().numpy()

        obj_len = len(obj_frames)
        obj_loss_curve = np.zeros(obj_len, dtype=np.float32)
        obj_count_curve = np.zeros(obj_len, dtype=np.float32)

        for b_idx in range(len(input_list)):
            seq_loss = loss_per_frame[b_idx]
            start_rel = b_idx * cfg.STRIDE
            end_rel = start_rel + cfg.SEQ_LEN
            obj_loss_curve[start_rel:end_rel] += seq_loss
            obj_count_curve[start_rel:end_rel] += 1

        obj_count_curve[obj_count_curve == 0] = 1
        obj_loss_curve = obj_loss_curve / obj_count_curve
        obj_loss_curve = scipy.ndimage.gaussian_filter1d(obj_loss_curve, sigma=sigma)

        track_score_curves.append((obj_frames, obj_loss_curve, float(np.max(obj_loss_curve))))

    lifecycle_threshold = 0.0
    if lifecycle_align and lifecycle_track_quantile > 0 and track_score_curves:
        track_scores = np.asarray([item[2] for item in track_score_curves], dtype=np.float32)
        lifecycle_threshold = float(np.quantile(track_scores, lifecycle_track_quantile))

    for obj_frames, obj_loss_curve, track_score in track_score_curves:
        if lifecycle_align and track_score >= lifecycle_threshold:
            obj_loss_curve = np.full_like(obj_loss_curve, track_score)

        for k, frame_idx in enumerate(obj_frames):
            if 0 <= frame_idx < num_frames and obj_loss_curve[k] > video_frame_scores[frame_idx]:
                video_frame_scores[frame_idx] = obj_loss_curve[k]

    return video_frame_scores


def compute_unexplained_frame_scores(
    region_df: pd.DataFrame,
    num_frames: int,
    alpha: float = 1.0,
    score_mode: str = "score",
    sigma: float = 2.0,
) -> np.ndarray:
    frame_scores = np.zeros(num_frames, dtype=np.float32)
    if len(region_df) == 0:
        return frame_scores

    for _, row in region_df.iterrows():
        if int(row["is_explained"]) == 1:
            continue
        frame_idx = int(row["frame_index"])
        if not (0 <= frame_idx < num_frames):
            continue

        if score_mode == "binary":
            score = 1.0
        else:
            score = 1.0 - float(row["best_explanation_score"])
        score *= alpha
        if score > frame_scores[frame_idx]:
            frame_scores[frame_idx] = score

    if sigma > 0 and np.max(frame_scores) > 0:
        frame_scores = scipy.ndimage.gaussian_filter1d(frame_scores, sigma=sigma)

    return frame_scores


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.nan_to_num(scores.astype(np.float32))
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min > 1e-6:
        return (scores - s_min) / (s_max - s_min)
    return np.zeros_like(scores)


def derive_video_name_from_tracks(track_df: pd.DataFrame) -> str:
    prefixes = track_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]
    return prefixes.mode().iloc[0]


def parse_args():
    parser = argparse.ArgumentParser(description="Fuse human-trajectory anomaly scores with unexplained motion scores.")
    parser.add_argument("--project_root", type=str,
                        default=r"D:\scut_project\Anomaly Detection Trajectory\highway_anomaly_5")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument("--region_explanations_csv", type=str, default="outputs/region_explanations.csv")
    parser.add_argument("--video_name", type=str, default=None,
                        help="Video id like 01_0027. If omitted, infer from filtered tracks.")
    parser.add_argument("--gt_mask", type=str, default=None,
                        help="Optional explicit ground-truth npy path. If omitted, derive from project datasets path.")
    parser.add_argument("--score_mode", choices=["score", "binary"], default="score")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--fuse_mode", choices=["max", "sum"], default="max")
    parser.add_argument(
        "--human_lifecycle_align",
        action="store_true",
        help=(
            "Align human trajectory scores to object lifecycle: if a track has a high anomaly score, "
            "assign its strongest track-level score to all frames where that track appears."
        ),
    )
    parser.add_argument(
        "--human_lifecycle_track_quantile",
        default=0.9,
        type=float,
        help="Only lifecycle-align tracks whose max backend score is above this per-video quantile. Use 0 to align all tracks.",
    )
    parser.add_argument("--output_csv", type=str, default="outputs/fusion_frame_scores.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root)
    tracks_csv = Path(args.tracks_csv)
    region_csv = Path(args.region_explanations_csv)
    output_csv = Path(args.output_csv)

    track_df = pd.read_csv(tracks_csv)
    region_df = pd.read_csv(region_csv)

    video_name = args.video_name or derive_video_name_from_tracks(track_df)
    video_tracks = track_df[track_df["track_id"].astype(str).str.startswith(f"{video_name}_")].copy()

    if args.gt_mask:
        gt_mask_path = Path(args.gt_mask)
    else:
        gt_mask_path = (
            project_root.parent.parent
            / "datasets"
            / "shanghaitech"
            / "shanghaitech"
            / "testing"
            / "test_frame_mask"
            / f"{video_name}.npy"
        )

    num_frames = derive_num_frames(gt_mask_path, video_tracks, region_df)
    human_scores = compute_human_frame_scores(
        video_tracks,
        project_root,
        num_frames,
        lifecycle_align=args.human_lifecycle_align,
        lifecycle_track_quantile=args.human_lifecycle_track_quantile,
    )
    unexplained_scores = compute_unexplained_frame_scores(
        region_df, num_frames, alpha=args.alpha, score_mode=args.score_mode
    )

    if args.fuse_mode == "sum":
        fused_scores = human_scores + unexplained_scores
    else:
        fused_scores = np.maximum(human_scores, unexplained_scores)

    human_norm = normalize_scores(human_scores)
    unexplained_norm = normalize_scores(unexplained_scores)
    fused_norm = normalize_scores(fused_scores)

    out_df = pd.DataFrame(
        {
            "frame_index": np.arange(num_frames),
            "human_score": human_norm,
            "unexplained_score": unexplained_norm,
            "fused_score": fused_norm,
        }
    )

    if gt_mask_path.exists():
        gt = np.load(gt_mask_path).astype(np.float32)
        if len(gt) != num_frames:
            min_len = min(len(gt), num_frames)
            gt = gt[:min_len]
            out_df = out_df.iloc[:min_len].copy()
            human_norm = human_norm[:min_len]
            unexplained_norm = unexplained_norm[:min_len]
            fused_norm = fused_norm[:min_len]
        out_df["gt"] = gt

        if len(np.unique(gt)) >= 2:
            auc_human = roc_auc_score(gt, human_norm)
            auc_unexplained = roc_auc_score(gt, unexplained_norm)
            auc_fused = roc_auc_score(gt, fused_norm)
            print(f"Video: {video_name}")
            print(f"Human-only AUC:       {auc_human:.4f}")
            print(f"Unexplained-only AUC: {auc_unexplained:.4f}")
            print(f"Fused AUC:            {auc_fused:.4f}")
        else:
            print(f"Video: {video_name}")
            print("GT labels do not contain both classes, skipped AUC.")
    else:
        print(f"Video: {video_name}")
        print(f"GT mask not found: {gt_mask_path}")
        print("Saved frame-level scores without AUC.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved fused frame scores to: {output_csv}")


if __name__ == "__main__":
    main()
