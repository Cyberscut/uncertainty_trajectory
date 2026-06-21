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
    scene_ids = df["video_name"].astype(str).str.split("_").str[0]
    for _, g in df.groupby(scene_ids):
        if g["gt"].nunique() > 1:
            vals.append(roc_auc_score(g["gt"], g[score_col]))
    return float(np.mean(vals))


def summarize(name: str, path_text: str):
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    score_col = detect_score_column(df)
    micro = roc_auc_score(df["gt"], df[score_col])
    macro = compute_macro(df, score_col)
    return df, score_col, micro, macro


def scene_delta(df_a: pd.DataFrame, col_a: str, df_b: pd.DataFrame, col_b: str):
    rows = []
    a_scene = df_a["video_name"].astype(str).str.split("_").str[0]
    b_scene = df_b["video_name"].astype(str).str.split("_").str[0]
    for scene, ga in df_a.groupby(a_scene):
        gb = df_b[b_scene == scene]
        if ga["gt"].nunique() <= 1:
            continue
        auc_a = roc_auc_score(ga["gt"], ga[col_a])
        auc_b = roc_auc_score(gb["gt"], gb[col_b])
        rows.append((scene, auc_a, auc_b, auc_b - auc_a))
    rows.sort(key=lambda x: x[3], reverse=True)
    return rows


def print_top_cases(df: pd.DataFrame, score_col: str, title: str, gt_value: int, ascending: bool, topk: int):
    part = df[df["gt"] == gt_value].sort_values(score_col, ascending=ascending).head(topk)
    print(title)
    print(part[["video_name", "frame_index", "gt", score_col]].to_string(index=False))
    print()


def main():
    parser = argparse.ArgumentParser(description="Compare postprocess variants for the current best backend.")
    parser.add_argument(
        "--base_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument(
        "--prefix_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign_prefix32.csv",
    )
    parser.add_argument(
        "--trackgate_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_best_trackcount_gating.csv",
    )
    parser.add_argument("--topk", type=int, default=15)
    args = parser.parse_args()

    base_df, base_col, base_micro, base_macro = summarize("base", args.base_csv)
    prefix_df, prefix_col, prefix_micro, prefix_macro = summarize("prefix32", args.prefix_csv)
    gate_df, gate_col, gate_micro, gate_macro = summarize("trackgate", args.trackgate_csv)

    print("== Variant Summary ==")
    print("variant\tmicro\tmacro")
    print(f"base_noalign\t{base_micro:.4f}\t{base_macro:.4f}")
    print(f"prefix32_zero\t{prefix_micro:.4f}\t{prefix_macro:.4f}")
    print(f"trackgate_best\t{gate_micro:.4f}\t{gate_macro:.4f}")
    print()

    print("== Scene Delta: prefix32_zero vs trackgate_best ==")
    print("scene\tprefix32\ttrackgate\tdelta")
    for scene, auc_a, auc_b, delta in scene_delta(prefix_df, prefix_col, gate_df, gate_col):
        print(f"{scene}\t{auc_a:.4f}\t{auc_b:.4f}\t{delta:+.4f}")
    print()

    print_top_cases(prefix_df, prefix_col, "== Prefix32 False Positives Top ==", 0, False, args.topk)
    print_top_cases(gate_df, gate_col, "== TrackGate False Positives Top ==", 0, False, args.topk)
    print_top_cases(prefix_df, prefix_col, "== Prefix32 False Negatives Top ==", 1, True, args.topk)
    print_top_cases(gate_df, gate_col, "== TrackGate False Negatives Top ==", 1, True, args.topk)


if __name__ == "__main__":
    main()
