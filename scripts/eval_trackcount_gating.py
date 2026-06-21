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


def build_track_count(tracks_df: pd.DataFrame) -> pd.DataFrame:
    if "video_name" not in tracks_df.columns:
        tracks_df = tracks_df.copy()
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]
    counts = (
        tracks_df.groupby(["video_name", "frame_index"])["track_id"]
        .nunique()
        .reset_index(name="active_tracks")
    )
    return counts


def evaluate(df: pd.DataFrame, score_col: str) -> tuple[float, float]:
    micro = roc_auc_score(df["gt"], df[score_col])
    macro = compute_macro(df, score_col)
    return micro, macro


def main():
    parser = argparse.ArgumentParser(description="Evaluate active-track-count gating on an existing result CSV.")
    parser.add_argument(
        "--input_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument(
        "--tracks_csv",
        default="outputs/human_tracks.csv",
    )
    parser.add_argument(
        "--thresholds",
        default="2,3,4,5,6,8",
        help="Comma-separated active-track thresholds.",
    )
    parser.add_argument(
        "--frame_prefixes",
        default="0,5,10",
        help="Optional hard warmup prefixes combined with track gating.",
    )
    parser.add_argument(
        "--output_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_best_trackcount_gating.csv",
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
    counts_df = build_track_count(tracks_df)

    merged = result_df.merge(counts_df, on=["video_name", "frame_index"], how="left")
    merged["active_tracks"] = merged["active_tracks"].fillna(0).astype(np.float32)

    best_df = merged.copy()
    best_name = "baseline"
    best_param = "0"
    best_micro, best_macro = evaluate(best_df, score_col)

    print("strategy\tparam\tmicro\tmacro")
    print(f"baseline\t0\t{best_micro:.4f}\t{best_macro:.4f}")

    thresholds = [int(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    frame_prefixes = [int(x.strip()) for x in args.frame_prefixes.split(",") if x.strip()]

    for threshold in thresholds:
        cur = merged.copy()
        factor = np.clip(cur["active_tracks"].to_numpy(dtype=np.float32) / float(threshold), 0.0, 1.0)
        cur[score_col] = cur[score_col].to_numpy(dtype=np.float32) * factor
        micro, macro = evaluate(cur, score_col)
        print(f"track_gate\t{threshold}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "track_gate", str(threshold), micro, macro

        for prefix in frame_prefixes:
            cur2 = cur.copy()
            cur2.loc[cur2["frame_index"] < prefix, score_col] = 0.0
            micro2, macro2 = evaluate(cur2, score_col)
            print(f"track_gate+prefix\t{threshold}:{prefix}\t{micro2:.4f}\t{macro2:.4f}")
            if micro2 > best_micro or (abs(micro2 - best_micro) < 1e-8 and macro2 > best_macro):
                best_df, best_name, best_param, best_micro, best_macro = cur2, "track_gate+prefix", f"{threshold}:{prefix}", micro2, macro2

    print()
    print(f"best_strategy={best_name}")
    print(f"best_param={best_param}")
    print(f"best_micro={best_micro:.4f}")
    print(f"best_macro={best_macro:.4f}")

    best_df.to_csv(args.output_csv, index=False)
    print(f"saved_best_csv={args.output_csv}")


if __name__ == "__main__":
    main()
