import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage
from sklearn.metrics import roc_auc_score


def detect_score_column(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if c.endswith("_score") and c != "gt"]
    if not cols:
        raise ValueError("No score column found.")
    return cols[-1]


def compute_macro(df: pd.DataFrame, score_col: str) -> float:
    vals = []
    scene_ids = df["video_name"].astype(str).str.split("_").str[0]
    for _, g in df.groupby(scene_ids):
        if g["gt"].nunique() > 1:
            vals.append(roc_auc_score(g["gt"], g[score_col]))
    return float(np.mean(vals))


def evaluate(df: pd.DataFrame, score_col: str) -> tuple[float, float]:
    micro = roc_auc_score(df["gt"], df[score_col])
    macro = compute_macro(df, score_col)
    return micro, macro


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


def apply_joint_gate(df: pd.DataFrame, score_col: str, age_thr: float, count_thr: float) -> pd.DataFrame:
    cur = df.copy()
    age_factor = np.clip(cur["mean_track_age"].to_numpy(dtype=np.float32) / float(age_thr), 0.0, 1.0)
    count_factor = np.clip(cur["active_tracks"].to_numpy(dtype=np.float32) / float(count_thr), 0.0, 1.0)
    cur[score_col] = cur[score_col].to_numpy(dtype=np.float32) * age_factor * count_factor
    return cur


def apply_gaussian(df: pd.DataFrame, score_col: str, sigma: float) -> pd.DataFrame:
    cur = df.copy()
    out = []
    for _, g in cur.groupby("video_name", sort=False):
        scores = g[score_col].to_numpy(dtype=np.float32)
        smooth = scipy.ndimage.gaussian_filter1d(scores, sigma=sigma)
        gg = g.copy()
        gg[score_col] = smooth
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def apply_prefix(cur: pd.DataFrame, score_col: str, prefix_len: int) -> pd.DataFrame:
    out = cur.copy()
    if prefix_len > 0:
        out.loc[out["frame_index"] < prefix_len, score_col] = 0.0
    return out


def main():
    parser = argparse.ArgumentParser(description="Long prefix sweep for joint gate + gaussian refinement.")
    parser.add_argument(
        "--input_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument(
        "--tracks_csv",
        default="outputs/human_tracks.csv",
    )
    parser.add_argument("--age_threshold", type=float, default=12.0)
    parser.add_argument("--count_threshold", type=float, default=4.0)
    parser.add_argument("--sigma", type=float, default=5.0)
    parser.add_argument(
        "--prefixes",
        default="0,5,10,15,20,25,32",
    )
    parser.add_argument(
        "--output_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_best_combined_long_prefix.csv",
    )
    args = parser.parse_args()

    result_path = Path(args.input_csv)
    tracks_path = Path(args.tracks_csv)
    if not result_path.exists():
        raise FileNotFoundError(result_path)
    if not tracks_path.exists():
        raise FileNotFoundError(tracks_path)

    result_df = pd.read_csv(result_path)
    score_col = detect_score_column(result_df)
    tracks_df = pd.read_csv(tracks_path)
    stats_df = build_track_stats(tracks_df)

    merged = result_df.merge(stats_df, on=["video_name", "frame_index"], how="left")
    merged["active_tracks"] = merged["active_tracks"].fillna(0).astype(np.float32)
    merged["mean_track_age"] = merged["mean_track_age"].fillna(0).astype(np.float32)

    refined = apply_joint_gate(merged, score_col, args.age_threshold, args.count_threshold)
    refined = apply_gaussian(refined, score_col, args.sigma)

    prefixes = [int(x.strip()) for x in args.prefixes.split(",") if x.strip()]
    best_df = refined.copy()
    best_prefix = 0
    best_micro, best_macro = evaluate(best_df, score_col)

    print("prefix\tmicro\tmacro")
    for prefix in prefixes:
        cur = apply_prefix(refined, score_col, prefix)
        micro, macro = evaluate(cur, score_col)
        print(f"{prefix}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df = cur
            best_prefix = prefix
            best_micro = micro
            best_macro = macro

    print()
    print(f"best_prefix={best_prefix}")
    print(f"best_micro={best_micro:.4f}")
    print(f"best_macro={best_macro:.4f}")

    best_df.to_csv(args.output_csv, index=False)
    print(f"saved_best_csv={args.output_csv}")


if __name__ == "__main__":
    main()
