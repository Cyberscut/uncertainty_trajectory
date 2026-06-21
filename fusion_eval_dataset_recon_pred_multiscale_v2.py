import argparse
import importlib.util
import warnings
from pathlib import Path
from types import SimpleNamespace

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


def parse_scales(scale_text):
    scales = []
    for item in scale_text.split(","):
        left, right = item.lower().split("x")
        scales.append((int(left), int(right)))
    return scales


def parse_scale_path_map(map_text):
    mapping = {}
    if not map_text:
        return mapping
    for item in map_text.split(","):
        key, path = item.split("=", 1)
        left, right = key.lower().split("x")
        mapping[(int(left), int(right))] = path
    return mapping


def percentile_or_zero(values, percentile):
    if len(values) == 0:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), percentile))


def inverse_scale_sequence(scaler, values):
    shape = values.shape
    return scaler.inverse_transform(values.reshape(-1, shape[-1])).reshape(shape)


def compute_scale_scores(video_tracks, project_root, num_frames, scale, args):
    seq_len, pred_len = scale
    config_module = load_module(project_root / "config.py", f"recon_pred_v2_config_{seq_len}_{pred_len}")
    model_module = load_module(project_root / "model_recon_pred.py", f"recon_pred_v2_model_{seq_len}_{pred_len}")
    cfg = config_module.Config()
    cfg.SEQ_LEN = seq_len
    cfg.PRED_LEN = pred_len
    default_model_path = str(
        Path(cfg.CHECKPOINT_DIR) / f"transformer_recon_pred_v2_L{seq_len}_H{pred_len}.pth"
    )
    default_scaler_path = str(
        Path(cfg.CHECKPOINT_DIR) / f"scaler_recon_pred_v2_L{seq_len}_H{pred_len}.pkl"
    )
    model_path_map = parse_scale_path_map(getattr(args, "model_path_map", ""))
    scaler_path_map = parse_scale_path_map(getattr(args, "scaler_path_map", ""))
    if scale in model_path_map:
        cfg.RECON_PRED_MODEL_PATH = model_path_map[scale]
        cfg.RECON_PRED_SCALER_PATH = scaler_path_map.get(scale, default_scaler_path)
    elif getattr(args, "model_path", None):
        cfg.RECON_PRED_MODEL_PATH = args.model_path
        cfg.RECON_PRED_SCALER_PATH = args.scaler_path
    elif getattr(args, "v2b_anchor_long", False) and (seq_len, pred_len) == (20, 5):
        cfg.RECON_PRED_MODEL_PATH = str(Path(cfg.CHECKPOINT_DIR) / "transformer_recon_pred.pth")
        cfg.RECON_PRED_SCALER_PATH = str(Path(cfg.CHECKPOINT_DIR) / "scaler_recon_pred.pkl")
    else:
        cfg.RECON_PRED_MODEL_PATH = default_model_path
        cfg.RECON_PRED_SCALER_PATH = default_scaler_path

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    scaler_path = project_root / cfg.RECON_PRED_SCALER_PATH
    model_path = project_root / cfg.RECON_PRED_MODEL_PATH
    if not scaler_path.exists() or not model_path.exists():
        raise FileNotFoundError(f"Missing V2 scale checkpoint: L={seq_len}, H={pred_len}")

    scaler = joblib.load(scaler_path)
    model = model_module.TrajectoryReconPredTransformer(cfg).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    frame_scores = np.zeros(num_frames, dtype=np.float32)
    min_len = cfg.SEQ_LEN + cfg.PRED_LEN
    if len(video_tracks) == 0:
        return frame_scores

    feature_weights = torch.tensor([1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0]).to(device)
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
        starts = []
        for j in range(0, len(obj_feats) - min_len + 1, cfg.STRIDE):
            past_list.append(obj_feats[j : j + cfg.SEQ_LEN])
            starts.append(j)
        if not past_list:
            continue

        past_array = np.asarray(past_list, dtype=np.float32)
        past_tensor = torch.tensor(past_array, dtype=torch.float32).to(device)
        with torch.no_grad():
            reconstruction, _prediction = model(past_tensor)
            if args.score_space == "raw":
                recon_array = reconstruction.cpu().numpy()
                recon_raw = inverse_scale_sequence(scaler, recon_array)
                past_raw = inverse_scale_sequence(scaler, past_array)
                recon_loss = np.mean((recon_raw - past_raw) ** 2, axis=2)
            else:
                recon_diff = ((reconstruction - past_tensor) ** 2) * feature_weights
                recon_loss = torch.mean(recon_diff, dim=2).cpu().numpy()

        obj_curve = np.zeros(len(obj_frames), dtype=np.float32)
        obj_count = np.zeros(len(obj_frames), dtype=np.float32)
        window_scores = []
        for b_idx, start_rel in enumerate(starts):
            seq_loss = recon_loss[b_idx]
            window_scores.append(float(np.mean(seq_loss)))
            end_rel = start_rel + cfg.SEQ_LEN
            obj_curve[start_rel:end_rel] += seq_loss
            obj_count[start_rel:end_rel] += 1.0

        obj_count[obj_count == 0] = 1.0
        obj_curve = obj_curve / obj_count
        if args.sigma > 0:
            obj_curve = scipy.ndimage.gaussian_filter1d(obj_curve, sigma=args.sigma)

        track_score = percentile_or_zero(window_scores, args.track_percentile)
        track_curves.append((obj_frames, obj_curve, track_score))

    lifecycle_threshold = 0.0
    if args.lifecycle_align and args.lifecycle_track_quantile > 0 and track_curves:
        track_scores = np.asarray([item[2] for item in track_curves], dtype=np.float32)
        lifecycle_threshold = float(np.quantile(track_scores, args.lifecycle_track_quantile))

    for obj_frames, obj_curve, track_score in track_curves:
        if args.lifecycle_align and track_score >= lifecycle_threshold:
            obj_curve = np.full_like(obj_curve, track_score)
        for k, frame_idx in enumerate(obj_frames):
            if 0 <= frame_idx < num_frames and obj_curve[k] > frame_scores[frame_idx]:
                frame_scores[frame_idx] = obj_curve[k]

    return frame_scores


def evaluate_dataset(args):
    project_root = Path(args.project_root)
    scales = parse_scales(args.scales)
    tracks_df = pd.read_csv(args.tracks_csv)
    if "video_name" not in tracks_df.columns:
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]

    gt_files = sorted(Path(args.mask_dir).glob("*.npy"))
    if not gt_files:
        raise FileNotFoundError(f"No gt mask files found in {args.mask_dir}")

    all_rows = []
    all_gt = []
    all_scores = []
    scene_groups = {}

    for gt_path in gt_files:
        video_name = gt_path.stem
        gt = np.load(gt_path).astype(np.float32)
        video_tracks = tracks_df[tracks_df["video_name"] == video_name].copy()

        scale_scores = []
        scale_norm_scores = []
        for scale in scales:
            raw = compute_scale_scores(video_tracks, project_root, len(gt), scale, args)
            scale_scores.append(raw)
            scale_norm_scores.append(normalize_scores(raw))

        fused = np.max(np.stack(scale_norm_scores, axis=0), axis=0)

        scene_id = video_name.split("_")[0]
        scene_groups.setdefault(scene_id, {"gt": [], "score": []})
        scene_groups[scene_id]["gt"].extend(gt.tolist())
        scene_groups[scene_id]["score"].extend(fused.tolist())

        for frame_idx in range(len(gt)):
            row = {
                "video_name": video_name,
                "frame_index": frame_idx,
                "gt": float(gt[frame_idx]),
                "human_recon_pred_multiscale_v2_score": float(fused[frame_idx]),
            }
            for scale, raw, norm in zip(scales, scale_scores, scale_norm_scores):
                seq_len, pred_len = scale
                row[f"score_L{seq_len}_H{pred_len}"] = float(norm[frame_idx])
                row[f"score_raw_L{seq_len}_H{pred_len}"] = float(raw[frame_idx])
            all_rows.append(row)

        all_gt.extend(gt.tolist())
        all_scores.extend(fused.tolist())

    auc = roc_auc_score(np.asarray(all_gt), np.asarray(all_scores))
    print("=" * 60)
    print(f"ReconPred V2 Multi-scale Human-only AUC: {auc:.4f}")
    print(
        f"Settings: scales={args.scales}, scale_fusion=max(normalized scale scores), "
        f"score_space={args.score_space}, "
        f"track_p{args.track_percentile:g}, lifecycle={args.lifecycle_align}, "
        f"q={args.lifecycle_track_quantile:g}"
    )
    print("=" * 60)

    if args.macro:
        scene_aucs = []
        print("Scene-level AUC:")
        for scene_id in sorted(scene_groups):
            gt = np.asarray(scene_groups[scene_id]["gt"])
            score = np.asarray(scene_groups[scene_id]["score"])
            if len(np.unique(gt)) < 2:
                continue
            scene_auc = roc_auc_score(gt, score)
            scene_aucs.append(scene_auc)
            print(f"  Scene {scene_id}: human_multiscale_v2={scene_auc:.4f}")
        if scene_aucs:
            print("-" * 60)
            print(f"Macro ReconPred V2 Multi-scale Human-only AUC: {np.mean(scene_aucs):.4f}")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output_path, index=False)
    print(f"Saved V2 multi-scale scores to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ReconPred V2 multi-scale trajectory backend.")
    parser.add_argument("--project_root", type=str, default="highway_anomaly")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        type=str,
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--scales", type=str, default="8x2,16x4,32x8")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--scaler_path", type=str, default="")
    parser.add_argument("--model_path_map", type=str, default="")
    parser.add_argument("--scaler_path_map", type=str, default="")
    parser.add_argument("--score_space", choices=["norm", "raw"], default="norm")
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--track_percentile", type=float, default=80.0)
    parser.add_argument("--lifecycle_align", action="store_true")
    parser.add_argument("--lifecycle_track_quantile", type=float, default=0.9)
    parser.add_argument("--macro", action="store_true")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="outputs/fusion_dataset_scores_recon_pred_multiscale_v2.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate_dataset(parse_args())
