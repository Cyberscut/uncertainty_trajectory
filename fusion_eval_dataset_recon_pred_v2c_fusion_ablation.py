import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def load_scores(csv_path):
    df = pd.read_csv(csv_path)
    required = {"video_name", "frame_index", "gt", "score_L20_H5", "score_L32_H8"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    return df


def normalize(values):
    values = np.nan_to_num(values.astype(np.float32))
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax - vmin > 1e-6:
        return (values - vmin) / (vmax - vmin)
    return np.zeros_like(values)


def fuse_scores(df, args):
    l20 = df["score_L20_H5"].to_numpy(dtype=np.float32)
    l32 = df["score_L32_H8"].to_numpy(dtype=np.float32)

    if args.fusion_mode == "l32":
        return l32
    if args.fusion_mode == "max":
        return np.maximum(l20, l32)
    if args.fusion_mode == "weighted":
        return args.l20_weight * l20 + args.l32_weight * l32
    if args.fusion_mode == "gated":
        gate = l20 >= args.l20_gate
        fused = l32.copy()
        fused[gate] = np.maximum(fused[gate], args.gated_l20_boost * l20[gate])
        return fused
    if args.fusion_mode == "scene_weighted":
        fused = np.zeros_like(l32)
        for _video_name, idx in df.groupby("video_name").groups.items():
            idx = np.asarray(list(idx))
            l20_v = l20[idx]
            l32_v = l32[idx]
            # Favor the scale with stronger within-video separation.
            sep20 = float(np.percentile(l20_v, 95) - np.percentile(l20_v, 50))
            sep32 = float(np.percentile(l32_v, 95) - np.percentile(l32_v, 50))
            if sep20 + sep32 > 1e-6:
                w20 = sep20 / (sep20 + sep32)
            else:
                w20 = args.l20_weight
            w20 = float(np.clip(w20, args.min_scene_l20_weight, args.max_scene_l20_weight))
            fused[idx] = w20 * l20_v + (1.0 - w20) * l32_v
        return fused
    raise ValueError(f"Unknown fusion_mode: {args.fusion_mode}")


def evaluate(args):
    df = load_scores(args.input_csv)
    fused = normalize(fuse_scores(df, args)) if args.global_normalize else fuse_scores(df, args)
    df["human_recon_pred_v2c_score"] = fused

    gt = df["gt"].to_numpy(dtype=np.float32)
    micro = roc_auc_score(gt, fused)
    scene_aucs = []
    scene_rows = []
    for scene_id, group in df.groupby(df["video_name"].str.split("_").str[0]):
        y = group["gt"].to_numpy(dtype=np.float32)
        score = group["human_recon_pred_v2c_score"].to_numpy(dtype=np.float32)
        if len(np.unique(y)) < 2:
            continue
        auc = roc_auc_score(y, score)
        scene_aucs.append(auc)
        scene_rows.append((scene_id, auc))

    macro = float(np.mean(scene_aucs)) if scene_aucs else float("nan")
    print("=" * 60)
    print(f"ReconPred V2c Fusion AUC: micro={micro:.4f}, macro={macro:.4f}")
    print(
        f"mode={args.fusion_mode}, l20_weight={args.l20_weight:g}, "
        f"l32_weight={args.l32_weight:g}, l20_gate={args.l20_gate:g}"
    )
    print("=" * 60)
    if args.macro:
        print("Scene-level AUC:")
        for scene_id, auc in scene_rows:
            print(f"  Scene {scene_id}: {auc:.4f}")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved V2c fusion scores to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="V2c fusion ablation for L20/H5 and L32/H8 scores.")
    parser.add_argument(
        "--input_csv",
        type=str,
        default="outputs/fusion_dataset_scores_recon_pred_v2b_L20_L32_align.csv",
    )
    parser.add_argument(
        "--fusion_mode",
        choices=["l32", "max", "weighted", "gated", "scene_weighted"],
        default="weighted",
    )
    parser.add_argument("--l20_weight", type=float, default=0.3)
    parser.add_argument("--l32_weight", type=float, default=0.7)
    parser.add_argument("--l20_gate", type=float, default=0.85)
    parser.add_argument("--gated_l20_boost", type=float, default=1.0)
    parser.add_argument("--min_scene_l20_weight", type=float, default=0.1)
    parser.add_argument("--max_scene_l20_weight", type=float, default=0.5)
    parser.add_argument("--global_normalize", action="store_true")
    parser.add_argument("--macro", action="store_true")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="outputs/fusion_dataset_scores_recon_pred_v2c_fusion.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
