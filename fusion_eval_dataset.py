import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fusion_eval import (
    compute_human_frame_scores,
    compute_unexplained_frame_scores,
    normalize_scores,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Dataset-level fusion evaluation with human and unexplained motion branches.")
    parser.add_argument("--project_root", type=str,
                        default=r"D:\scut_project\Anomaly Detection Trajectory\highway_anomaly_5")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument("--region_explanations_csv", type=str, default="outputs/region_explanations.csv")
    parser.add_argument("--mask_dir", type=str, default=None)
    parser.add_argument("--score_mode", choices=["score", "binary"], default="score")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--fuse_mode", choices=["max", "sum"], default="max")
    parser.add_argument(
        "--human_lifecycle_align",
        action="store_true",
        help="Backfill each detected abnormal trajectory's strongest score to all frames where that track appears.",
    )
    parser.add_argument(
        "--human_lifecycle_track_quantile",
        default=0.9,
        type=float,
        help="Only lifecycle-align tracks whose max backend score is above this per-video quantile. Use 0 to align all tracks.",
    )
    parser.add_argument("--macro", action="store_true", help="Also report macro-AUC over scene ids.")
    parser.add_argument("--output_csv", type=str, default="outputs/fusion_dataset_scores.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root)
    tracks_df = pd.read_csv(args.tracks_csv)
    regions_df = pd.read_csv(args.region_explanations_csv)

    if "video_name" not in tracks_df.columns:
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]
    if "video_name" not in regions_df.columns:
        print(
            "Warning: region_explanations.csv does not contain video_name; "
            "residual branch will be treated as empty for dataset-level evaluation."
        )
        regions_df = pd.DataFrame(columns=["video_name"])

    if args.mask_dir:
        mask_dir = Path(args.mask_dir)
    else:
        mask_dir = (
            project_root.parent.parent
            / "datasets"
            / "shanghaitech"
            / "shanghaitech"
            / "testing"
            / "test_frame_mask"
        )
    gt_files = sorted(mask_dir.glob("*.npy"))
    if not gt_files:
        raise FileNotFoundError(f"No gt mask files found in {mask_dir}")

    all_rows = []
    all_gt = []
    all_human = []
    all_unexplained = []
    all_fused = []
    scene_groups = {}

    for gt_path in gt_files:
        video_name = gt_path.stem
        gt = np.load(gt_path).astype(np.float32)
        num_frames = len(gt)

        video_tracks = tracks_df[tracks_df["video_name"] == video_name].copy()
        video_regions = regions_df[regions_df["video_name"] == video_name].copy()

        human_scores = compute_human_frame_scores(
            video_tracks,
            project_root,
            num_frames,
            lifecycle_align=args.human_lifecycle_align,
            lifecycle_track_quantile=args.human_lifecycle_track_quantile,
        )
        unexplained_scores = compute_unexplained_frame_scores(
            video_regions,
            num_frames,
            alpha=args.alpha,
            score_mode=args.score_mode,
        )

        if args.fuse_mode == "sum":
            fused_scores = human_scores + unexplained_scores
        else:
            fused_scores = np.maximum(human_scores, unexplained_scores)

        human_norm = normalize_scores(human_scores)
        unexplained_norm = normalize_scores(unexplained_scores)
        fused_norm = normalize_scores(fused_scores)

        scene_id = video_name.split("_")[0]
        scene_groups.setdefault(scene_id, {"gt": [], "human": [], "unexplained": [], "fused": []})
        scene_groups[scene_id]["gt"].extend(gt.tolist())
        scene_groups[scene_id]["human"].extend(human_norm.tolist())
        scene_groups[scene_id]["unexplained"].extend(unexplained_norm.tolist())
        scene_groups[scene_id]["fused"].extend(fused_norm.tolist())

        for frame_idx in range(num_frames):
            all_rows.append(
                {
                    "video_name": video_name,
                    "frame_index": frame_idx,
                    "gt": float(gt[frame_idx]),
                    "human_score": float(human_norm[frame_idx]),
                    "unexplained_score": float(unexplained_norm[frame_idx]),
                    "fused_score": float(fused_norm[frame_idx]),
                }
            )

        all_gt.extend(gt.tolist())
        all_human.extend(human_norm.tolist())
        all_unexplained.extend(unexplained_norm.tolist())
        all_fused.extend(fused_norm.tolist())

    all_gt = np.asarray(all_gt)
    all_human = np.asarray(all_human)
    all_unexplained = np.asarray(all_unexplained)
    all_fused = np.asarray(all_fused)

    auc_human = roc_auc_score(all_gt, all_human)
    auc_unexplained = roc_auc_score(all_gt, all_unexplained)
    auc_fused = roc_auc_score(all_gt, all_fused)

    print("=" * 60)
    print(f"Dataset Human-only AUC:       {auc_human:.4f}")
    print(f"Dataset Unexplained-only AUC: {auc_unexplained:.4f}")
    print(f"Dataset Fused AUC:            {auc_fused:.4f}")
    print("=" * 60)

    if args.macro:
        human_scene_scores = []
        unexplained_scene_scores = []
        fused_scene_scores = []
        print("Scene-level AUC:")
        for scene_id in sorted(scene_groups.keys()):
            gt = np.asarray(scene_groups[scene_id]["gt"])
            if len(np.unique(gt)) < 2:
                continue
            hs = roc_auc_score(gt, np.asarray(scene_groups[scene_id]["human"]))
            us = roc_auc_score(gt, np.asarray(scene_groups[scene_id]["unexplained"]))
            fs = roc_auc_score(gt, np.asarray(scene_groups[scene_id]["fused"]))
            human_scene_scores.append(hs)
            unexplained_scene_scores.append(us)
            fused_scene_scores.append(fs)
            print(f"  Scene {scene_id}: human={hs:.4f}, unexplained={us:.4f}, fused={fs:.4f}")
        if human_scene_scores:
            print("-" * 60)
            print(f"Macro Human-only AUC:       {np.mean(human_scene_scores):.4f}")
            print(f"Macro Unexplained-only AUC: {np.mean(unexplained_scene_scores):.4f}")
            print(f"Macro Fused AUC:            {np.mean(fused_scene_scores):.4f}")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output_path, index=False)
    print(f"Saved dataset-level fused frame scores to: {output_path}")


if __name__ == "__main__":
    main()
