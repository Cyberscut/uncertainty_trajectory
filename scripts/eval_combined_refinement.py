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


def apply_prefix(cur: pd.DataFrame, score_col: str, prefix_len: int) -> pd.DataFrame:
    out = cur.copy()
    if prefix_len > 0:
        out.loc[out["frame_index"] < prefix_len, score_col] = 0.0
    return out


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


def main():
    parser = argparse.ArgumentParser(description="Evaluate joint gate + temporal refinement combinations.")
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
    parser.add_argument("--sigmas", default="1,2,3,5")
    parser.add_argument("--prefixes", default="0,5,10,15")
    parser.add_argument(
        "--output_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_best_combined_refine.csv",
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

    best_df = merged.copy()
    best_name = "baseline"
    best_param = "0"
    best_micro, best_macro = evaluate(best_df, score_col)

    print("strategy\tparam\tmicro\tmacro")
    print(f"baseline\t0\t{best_micro:.4f}\t{best_macro:.4f}")

    sigmas = [float(x.strip()) for x in args.sigmas.split(",") if x.strip()]
    prefixes = [int(x.strip()) for x in args.prefixes.split(",") if x.strip()]

    gated = apply_joint_gate(merged, score_col, args.age_threshold, args.count_threshold)
    micro, macro = evaluate(gated, score_col)
    print(f"joint_gate\t{args.age_threshold:g}:{args.count_threshold:g}\t{micro:.4f}\t{macro:.4f}")
    if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
        best_df, best_name, best_param, best_micro, best_macro = gated, "joint_gate", f"{args.age_threshold:g}:{args.count_threshold:g}", micro, macro

    for prefix in prefixes:
        cur = apply_prefix(gated, score_col, prefix)
        micro, macro = evaluate(cur, score_col)
        print(f"joint_gate+prefix\t{prefix}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "joint_gate+prefix", f"{prefix}", micro, macro

    for sigma in sigmas:
        cur = apply_gaussian(gated, score_col, sigma)
        micro, macro = evaluate(cur, score_col)
        print(f"joint_gate+gaussian\t{sigma:g}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "joint_gate+gaussian", f"{sigma:g}", micro, macro

        for prefix in prefixes:
            cur2 = apply_prefix(cur, score_col, prefix)
            micro2, macro2 = evaluate(cur2, score_col)
            print(f"joint_gate+gaussian+prefix\t{sigma:g}:{prefix}\t{micro2:.4f}\t{macro2:.4f}")
            if micro2 > best_micro or (abs(micro2 - best_micro) < 1e-8 and macro2 > best_macro):
                best_df, best_name, best_param, best_micro, best_macro = cur2, "joint_gate+gaussian+prefix", f"{sigma:g}:{prefix}", micro2, macro2

    print()
    print(f"best_strategy={best_name}")
    print(f"best_param={best_param}")
    print(f"best_micro={best_micro:.4f}")
    print(f"best_macro={best_macro:.4f}")

    best_df.to_csv(args.output_csv, index=False)
    print(f"saved_best_csv={args.output_csv}")


if __name__ == "__main__":
    main()
