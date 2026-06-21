import argparse
import importlib.util
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import roc_auc_score

from fusion_eval import calculate_features_vectorized, normalize_scores, smooth_trajectory_df

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def load_module(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def patch_config(cfg, args):
    cfg.PRED_LEN = args.pred_len
    cfg.RECON_WEIGHT = args.recon_weight
    cfg.PRED_WEIGHT = args.pred_weight
    cfg.RECON_PRED_MODEL_PATH = str(Path(cfg.CHECKPOINT_DIR) / args.model_name)
    cfg.RECON_PRED_SCALER_PATH = str(Path(cfg.CHECKPOINT_DIR) / args.scaler_name)
    return cfg


def percentile_or_zero(values, percentile):
    if len(values) == 0:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), percentile))


def compute_recon_pred_frame_scores(
    video_tracks,
    project_root,
    num_frames,
    args,
):
    config_module = load_module(project_root / "config.py", "recon_pred_config")
    model_module = load_module(project_root / "model_recon_pred.py", "recon_pred_model")
    cfg = patch_config(config_module.Config(), args)

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    scaler = joblib.load(project_root / cfg.RECON_PRED_SCALER_PATH)
    model = model_module.TrajectoryReconPredTransformer(cfg).to(device)
    model.load_state_dict(torch.load(project_root / cfg.RECON_PRED_MODEL_PATH, map_location=device))
    model.eval()

    feature_weights = torch.tensor([1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0]).to(device)
    frame_scores = np.zeros(num_frames, dtype=np.float32)
    recon_frame_scores = np.zeros(num_frames, dtype=np.float32)
    pred_frame_scores = np.zeros(num_frames, dtype=np.float32)
    min_len = cfg.SEQ_LEN + cfg.PRED_LEN

    if len(video_tracks) == 0:
        return frame_scores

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
            past_list.append(obj_feats[j : j + cfg.SEQ_LEN])
            future_list.append(obj_feats[j + cfg.SEQ_LEN : j + min_len])
            starts.append(j)
        if not past_list:
            continue

        past_tensor = torch.tensor(np.asarray(past_list), dtype=torch.float32).to(device)
        future_tensor = torch.tensor(np.asarray(future_list), dtype=torch.float32).to(device)

        with torch.no_grad():
            reconstruction, prediction = model(past_tensor)
            recon_diff = ((reconstruction - past_tensor) ** 2) * feature_weights
            pred_diff = ((prediction - future_tensor) ** 2) * feature_weights
            recon_loss = torch.mean(recon_diff, dim=2).cpu().numpy()
            pred_loss = torch.mean(pred_diff, dim=2).cpu().numpy()

        obj_len = len(obj_frames)
        recon_curve = np.zeros(obj_len, dtype=np.float32)
        recon_count = np.zeros(obj_len, dtype=np.float32)
        pred_curve = np.zeros(obj_len, dtype=np.float32)
        pred_count = np.zeros(obj_len, dtype=np.float32)
        recon_window_scores = []
        pred_window_scores = []

        for b_idx, start_rel in enumerate(starts):
            recon_seq = recon_loss[b_idx]
            pred_seq = pred_loss[b_idx]
            recon_window_scores.append(float(np.mean(recon_seq)))
            pred_window_scores.append(float(np.mean(pred_seq)))

            past_start = start_rel
            past_end = past_start + cfg.SEQ_LEN
            recon_curve[past_start:past_end] += recon_seq
            recon_count[past_start:past_end] += 1.0

            future_start = past_end
            future_end = future_start + cfg.PRED_LEN
            pred_curve[future_start:future_end] += pred_seq
            pred_count[future_start:future_end] += 1.0

        recon_count[recon_count == 0] = 1.0
        pred_count[pred_count == 0] = 1.0
        recon_curve = recon_curve / recon_count
        pred_curve = pred_curve / pred_count
        obj_curve = args.recon_weight * recon_curve + args.pred_weight * pred_curve
        if args.sigma > 0:
            recon_curve = scipy.ndimage.gaussian_filter1d(recon_curve, sigma=args.sigma)
            pred_curve = scipy.ndimage.gaussian_filter1d(pred_curve, sigma=args.sigma)
            obj_curve = scipy.ndimage.gaussian_filter1d(obj_curve, sigma=args.sigma)

        recon_track_score = percentile_or_zero(recon_window_scores, args.track_percentile)
        pred_track_score = percentile_or_zero(pred_window_scores, args.track_percentile)
        track_score = args.recon_weight * recon_track_score + args.pred_weight * pred_track_score
        track_curves.append((obj_frames, obj_curve, track_score, recon_curve, pred_curve, recon_track_score, pred_track_score))

    if args.branch_norm_fusion and track_curves:
        recon_track_scores = np.asarray([item[5] for item in track_curves], dtype=np.float32)
        pred_track_scores = np.asarray([item[6] for item in track_curves], dtype=np.float32)
        recon_min, recon_max = float(np.min(recon_track_scores)), float(np.max(recon_track_scores))
        pred_min, pred_max = float(np.min(pred_track_scores)), float(np.max(pred_track_scores))
        calibrated = []
        for obj_frames, _obj_curve, _track_score, recon_curve, pred_curve, recon_track, pred_track in track_curves:
            recon_norm_curve = normalize_scores(recon_curve)
            pred_norm_curve = normalize_scores(pred_curve)
            obj_curve = args.recon_weight * recon_norm_curve + args.pred_weight * pred_norm_curve
            recon_track_norm = (recon_track - recon_min) / (recon_max - recon_min) if recon_max - recon_min > 1e-6 else 0.0
            pred_track_norm = (pred_track - pred_min) / (pred_max - pred_min) if pred_max - pred_min > 1e-6 else 0.0
            track_score = args.recon_weight * recon_track_norm + args.pred_weight * pred_track_norm
            calibrated.append((obj_frames, obj_curve, track_score, recon_norm_curve, pred_norm_curve, recon_track_norm, pred_track_norm))
        track_curves = calibrated

    lifecycle_threshold = 0.0
    if args.lifecycle_align and args.lifecycle_track_quantile > 0 and track_curves:
        track_scores = np.asarray([item[2] for item in track_curves], dtype=np.float32)
        lifecycle_threshold = float(np.quantile(track_scores, args.lifecycle_track_quantile))

    for item in track_curves:
        obj_frames, obj_curve, track_score = item[:3]
        if args.lifecycle_align and track_score >= lifecycle_threshold:
            obj_curve = np.full_like(obj_curve, track_score)
        for k, frame_idx in enumerate(obj_frames):
            if 0 <= frame_idx < num_frames and obj_curve[k] > frame_scores[frame_idx]:
                frame_scores[frame_idx] = obj_curve[k]
            if len(item) >= 5 and 0 <= frame_idx < num_frames:
                recon_curve = item[3]
                pred_curve = item[4]
                if recon_curve[k] > recon_frame_scores[frame_idx]:
                    recon_frame_scores[frame_idx] = recon_curve[k]
                if pred_curve[k] > pred_frame_scores[frame_idx]:
                    pred_frame_scores[frame_idx] = pred_curve[k]

    return frame_scores


def evaluate_dataset(args):
    project_root = Path(args.project_root)
    tracks_df = pd.read_csv(args.tracks_csv)
    if "video_name" not in tracks_df.columns:
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]

    mask_dir = Path(args.mask_dir)
    gt_files = sorted(mask_dir.glob("*.npy"))
    if not gt_files:
        raise FileNotFoundError(f"No gt mask files found in {mask_dir}")

    all_rows = []
    all_gt = []
    all_scores = []
    scene_groups = {}

    for gt_path in gt_files:
        video_name = gt_path.stem
        gt = np.load(gt_path).astype(np.float32)
        video_tracks = tracks_df[tracks_df["video_name"] == video_name].copy()
        raw_scores = compute_recon_pred_frame_scores(video_tracks, project_root, len(gt), args)
        norm_scores = normalize_scores(raw_scores)

        scene_id = video_name.split("_")[0]
        scene_groups.setdefault(scene_id, {"gt": [], "score": []})
        scene_groups[scene_id]["gt"].extend(gt.tolist())
        scene_groups[scene_id]["score"].extend(norm_scores.tolist())

        for frame_idx in range(len(gt)):
            all_rows.append(
                {
                    "video_name": video_name,
                    "frame_index": frame_idx,
                    "gt": float(gt[frame_idx]),
                    "human_recon_pred_score": float(norm_scores[frame_idx]),
                    "human_recon_pred_score_raw": float(raw_scores[frame_idx]),
                }
            )

        all_gt.extend(gt.tolist())
        all_scores.extend(norm_scores.tolist())

    all_gt = np.asarray(all_gt)
    all_scores = np.asarray(all_scores)
    auc = roc_auc_score(all_gt, all_scores)

    print("=" * 60)
    print(f"Recon+Pred Human-only AUC: {auc:.4f}")
    print(
        f"Settings: L=20, H={args.pred_len}, score={args.recon_weight:.2f}*recon+"
        f"{args.pred_weight:.2f}*pred, track_p{args.track_percentile:g}, "
        f"lifecycle={args.lifecycle_align}, q={args.lifecycle_track_quantile:g}"
    )
    print("=" * 60)

    if args.macro:
        scene_scores = []
        print("Scene-level AUC:")
        for scene_id in sorted(scene_groups):
            gt = np.asarray(scene_groups[scene_id]["gt"])
            score = np.asarray(scene_groups[scene_id]["score"])
            if len(np.unique(gt)) < 2:
                continue
            scene_auc = roc_auc_score(gt, score)
            scene_scores.append(scene_auc)
            print(f"  Scene {scene_id}: human_recon_pred={scene_auc:.4f}")
        if scene_scores:
            print("-" * 60)
            print(f"Macro Recon+Pred Human-only AUC: {np.mean(scene_scores):.4f}")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output_path, index=False)
    print(f"Saved Recon+Pred frame scores to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Dataset-level evaluation for Recon+Pred trajectory backend.")
    parser.add_argument("--project_root", type=str, default="highway_anomaly")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        type=str,
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--recon_weight", type=float, default=1.0)
    parser.add_argument("--pred_weight", type=float, default=0.0)
    parser.add_argument("--model_name", type=str, default="transformer_recon_pred.pth")
    parser.add_argument("--scaler_name", type=str, default="scaler_recon_pred.pkl")
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--track_percentile", type=float, default=80.0)
    parser.add_argument(
        "--branch_norm_fusion",
        action="store_true",
        help="Normalize recon and prediction scores per track/video before weighted fusion.",
    )
    parser.add_argument("--lifecycle_align", action="store_true")
    parser.add_argument("--lifecycle_track_quantile", type=float, default=0.9)
    parser.add_argument("--macro", action="store_true")
    parser.add_argument("--output_csv", type=str, default="outputs/fusion_dataset_scores_recon_pred.csv")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate_dataset(parse_args())
