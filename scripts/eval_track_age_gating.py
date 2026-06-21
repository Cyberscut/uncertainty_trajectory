import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def detect_score_column(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if c.endswith("_score") and c != "gt"]
    if not cols:
        raise ValueError("No score column found.")
    return cols[-1]


def compute_macro(df: pd.DataFrame, score_col: str) -> float:
    vals = []
    for _, g in df.groupby(df["video_name"].astype(str).str.split("_").str[0]):
        if g["gt"].nunique() > 1:
            vals.append(roc_auc_score(g["gt"], g[score_col]))
    return float(np.mean(vals))


def build_track_age(tracks_df: pd.DataFrame) -> pd.DataFrame:
    if "video_name" not in tracks_df.columns:
        tracks_df = tracks_df.copy()
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]

    tracks_df = tracks_df.sort_values(["video_name", "track_id", "frame_index"]).copy()
    tracks_df["track_age"] = tracks_df.groupby(["video_name", "track_id"]).cumcount() + 1

    age_stats = (
        tracks_df.groupby(["video_name", "frame_index"])["track_age"]
        .agg(active_tracks="count", mean_track_age="mean", max_track_age="max")
        .reset_index()
    )
    return age_stats


def evaluate(df: pd.DataFrame, score_col: str) -> tuple[float, float]:
    micro = roc_auc_score(df["gt"], df[score_col])
    macro = compute_macro(df, score_col)
    return micro, macro


def gate_by_mean_age(df: pd.DataFrame, score_col: str, threshold: float) -> pd.DataFrame:
    cur = df.copy()
    factor = np.clip(cur["mean_track_age"].to_numpy(dtype=np.float32) / float(threshold), 0.0, 1.0)
    cur[score_col] = cur[score_col].to_numpy(dtype=np.float32) * factor
    return cur


def gate_by_max_age(df: pd.DataFrame, score_col: str, threshold: float) -> pd.DataFrame:
    cur = df.copy()
    factor = np.clip(cur["max_track_age"].to_numpy(dtype=np.float32) / float(threshold), 0.0, 1.0)
    cur[score_col] = cur[score_col].to_numpy(dtype=np.float32) * factor
    return cur


def gate_by_age_and_count(df: pd.DataFrame, score_col: str, age_threshold: float, count_threshold: float) -> pd.DataFrame:
    cur = df.copy()
    age_factor = np.clip(cur["mean_track_age"].to_numpy(dtype=np.float32) / float(age_threshold), 0.0, 1.0)
    count_factor = np.clip(cur["active_tracks"].to_numpy(dtype=np.float32) / float(count_threshold), 0.0, 1.0)
    cur[score_col] = cur[score_col].to_numpy(dtype=np.float32) * age_factor * count_factor
    return cur


def apply_prefix_zero(df: pd.DataFrame, score_col: str, prefix_len: int) -> pd.DataFrame:
    cur = df.copy()
    if prefix_len > 0:
        cur.loc[cur["frame_index"] < prefix_len, score_col] = 0.0
    return cur


def main():
    parser = argparse.ArgumentParser(description="Evaluate track-age-aware gating strategies.")
    parser.add_argument(
        "--input_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument(
        "--tracks_csv",
        default="outputs/human_tracks.csv",
    )
    parser.add_argument(
        "--age_thresholds",
        default="2,4,6,8,10,12",
        help="Comma-separated thresholds for mean/max track age gating.",
    )
    parser.add_argument(
        "--count_thresholds",
        default="2,3,4,5",
        help="Comma-separated thresholds for joint age+count gating.",
    )
    parser.add_argument(
        "--prefixes",
        default="0,5,10",
        help="Comma-separated prefix lengths used after gating.",
    )
    parser.add_argument(
        "--output_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_best_track_age_gating.csv",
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
    age_df = build_track_age(tracks_df)

    merged = result_df.merge(age_df, on=["video_name", "frame_index"], how="left")
    merged["active_tracks"] = merged["active_tracks"].fillna(0).astype(np.float32)
    merged["mean_track_age"] = merged["mean_track_age"].fillna(0).astype(np.float32)
    merged["max_track_age"] = merged["max_track_age"].fillna(0).astype(np.float32)

    best_df = merged.copy()
    best_name = "baseline"
    best_param = "0"
    best_micro, best_macro = evaluate(best_df, score_col)

    print("strategy\tparam\tmicro\tmacro")
    print(f"baseline\t0\t{best_micro:.4f}\t{best_macro:.4f}")

    age_thresholds = [float(x.strip()) for x in args.age_thresholds.split(",") if x.strip()]
    count_thresholds = [float(x.strip()) for x in args.count_thresholds.split(",") if x.strip()]
    prefixes = [int(x.strip()) for x in args.prefixes.split(",") if x.strip()]

    for age_thr in age_thresholds:
        cur = gate_by_mean_age(merged, score_col, age_thr)
        micro, macro = evaluate(cur, score_col)
        print(f"mean_age\t{age_thr:g}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "mean_age", f"{age_thr:g}", micro, macro

        for prefix in prefixes:
            cur2 = apply_prefix_zero(cur, score_col, prefix)
            micro2, macro2 = evaluate(cur2, score_col)
            print(f"mean_age+prefix\t{age_thr:g}:{prefix}\t{micro2:.4f}\t{macro2:.4f}")
            if micro2 > best_micro or (abs(micro2 - best_micro) < 1e-8 and macro2 > best_macro):
                best_df, best_name, best_param, best_micro, best_macro = cur2, "mean_age+prefix", f"{age_thr:g}:{prefix}", micro2, macro2

        cur = gate_by_max_age(merged, score_col, age_thr)
        micro, macro = evaluate(cur, score_col)
        print(f"max_age\t{age_thr:g}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "max_age", f"{age_thr:g}", micro, macro

        for prefix in prefixes:
            cur2 = apply_prefix_zero(cur, score_col, prefix)
            micro2, macro2 = evaluate(cur2, score_col)
            print(f"max_age+prefix\t{age_thr:g}:{prefix}\t{micro2:.4f}\t{macro2:.4f}")
            if micro2 > best_micro or (abs(micro2 - best_micro) < 1e-8 and macro2 > best_macro):
                best_df, best_name, best_param, best_micro, best_macro = cur2, "max_age+prefix", f"{age_thr:g}:{prefix}", micro2, macro2

        for count_thr in count_thresholds:
            cur = gate_by_age_and_count(merged, score_col, age_thr, count_thr)
            micro, macro = evaluate(cur, score_col)
            print(f"mean_age*count\t{age_thr:g}:{count_thr:g}\t{micro:.4f}\t{macro:.4f}")
            if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
                best_df, best_name, best_param, best_micro, best_macro = cur, "mean_age*count", f"{age_thr:g}:{count_thr:g}", micro, macro

            for prefix in prefixes:
                cur2 = apply_prefix_zero(cur, score_col, prefix)
                micro2, macro2 = evaluate(cur2, score_col)
                print(f"mean_age*count+prefix\t{age_thr:g}:{count_thr:g}:{prefix}\t{micro2:.4f}\t{macro2:.4f}")
                if micro2 > best_micro or (abs(micro2 - best_micro) < 1e-8 and macro2 > best_macro):
                    best_df, best_name, best_param, best_micro, best_macro = cur2, "mean_age*count+prefix", f"{age_thr:g}:{count_thr:g}:{prefix}", micro2, macro2

    print()
    print(f"best_strategy={best_name}")
    print(f"best_param={best_param}")
    print(f"best_micro={best_micro:.4f}")
    print(f"best_macro={best_macro:.4f}")

    best_df.to_csv(args.output_csv, index=False)
    print(f"saved_best_csv={args.output_csv}")


if __name__ == "__main__":
    main()
