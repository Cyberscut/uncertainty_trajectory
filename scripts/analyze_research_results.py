import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


DEFAULT_FILES = [
    ("L20_align", "outputs/fusion_dataset_scores_recon_pred_recon_only_align.csv"),
    ("L20_noalign", "outputs/fusion_dataset_scores_recon_pred_recon_only_noalign.csv"),
    ("L32_align", "outputs/fusion_dataset_scores_recon_pred_v2_L32_align.csv"),
    ("L32_noalign", "outputs/fusion_dataset_scores_recon_pred_v2_L32_noalign.csv"),
    ("V2b_noalign_max", "outputs/fusion_dataset_scores_recon_pred_v2b_L20_L32_noalign.csv"),
    ("V2c_align_03_07", "outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_rerun.csv"),
    ("V2c_noalign_03_07", "outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv"),
    ("B16_align", "outputs/fusion_dataset_scores_recon_pred_bottleneck_v3_L32_H8_B16_align.csv"),
    ("B32_align", "outputs/fusion_dataset_scores_recon_pred_bottleneck_v3_L32_H8_B32_align.csv"),
]

FALLBACK_PATHS = {
    "outputs/fusion_dataset_scores_recon_pred_v2_L32_align.csv": [
        "outputs/fusion_dataset_scores_recon_pred_v2_L32_align_rerun.csv",
    ],
    "outputs/fusion_dataset_scores_recon_pred_v2_L32_noalign.csv": [
        "outputs/fusion_dataset_scores_recon_pred_v2_L32_noalign_rerun.csv",
    ],
    "outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_rerun.csv": [
        "outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07.csv",
    ],
}


def detect_score_column(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if c.endswith("_score") and c != "gt"]
    if not cols:
        raise ValueError("No score column found.")
    return cols[-1]


def scene_key(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split("_").str[0]


def load_csv(path_text: str) -> pd.DataFrame:
    path = resolve_existing_path(path_text)
    return pd.read_csv(path)


def resolve_existing_path(path_text: str) -> Path:
    candidates = [path_text] + FALLBACK_PATHS.get(path_text, [])
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing file: {path_text}")


def compute_micro_macro(df: pd.DataFrame, score_col: str) -> tuple[float, float]:
    y = df["gt"].to_numpy()
    s = df[score_col].to_numpy()
    micro = roc_auc_score(y, s)
    per_scene = []
    for _, g in df.groupby(scene_key(df["video_name"])):
        if g["gt"].nunique() > 1:
            per_scene.append(roc_auc_score(g["gt"], g[score_col]))
    macro = float(np.mean(per_scene))
    return micro, macro


def print_summary_table():
    print("== Summary Table ==")
    print("name\tmicro\tmacro")
    for name, path in DEFAULT_FILES:
        try:
            resolved = resolve_existing_path(path)
            df = pd.read_csv(resolved)
            score_col = detect_score_column(df)
            micro, macro = compute_micro_macro(df, score_col)
            print(f"{name}\t{micro:.4f}\t{macro:.4f}")
        except FileNotFoundError:
            print(f"{name}\tMISSING\tMISSING")
    print()


def print_scene_delta(align_csv: str, noalign_csv: str):
    a = load_csv(align_csv)
    b = load_csv(noalign_csv)
    sa = detect_score_column(a)
    sb = detect_score_column(b)

    rows = []
    a_scene = scene_key(a["video_name"])
    b_scene = scene_key(b["video_name"])
    for scene, ga in a.groupby(a_scene):
        gb = b[b_scene == scene]
        if ga["gt"].nunique() <= 1:
            continue
        auc_a = roc_auc_score(ga["gt"], ga[sa])
        auc_b = roc_auc_score(gb["gt"], gb[sb])
        rows.append((scene, auc_a, auc_b, auc_b - auc_a))

    rows.sort(key=lambda x: x[3], reverse=True)
    print("== Scene Delta: align vs noalign ==")
    print("scene\talign\tnoalign\tdelta")
    for scene, auc_a, auc_b, delta in rows:
        print(f"{scene}\t{auc_a:.4f}\t{auc_b:.4f}\t{delta:+.4f}")
    print()


def print_top_cases(best_csv: str, topk: int):
    df = load_csv(best_csv)
    score_col = detect_score_column(df)

    fps = df[df["gt"] == 0].sort_values(score_col, ascending=False).head(topk)
    fns = df[df["gt"] == 1].sort_values(score_col, ascending=True).head(topk)

    print("== Top False Positives ==")
    print(fps[["video_name", "frame_index", "gt", score_col]].to_string(index=False))
    print()
    print("== Top False Negatives ==")
    print(fns[["video_name", "frame_index", "gt", score_col]].to_string(index=False))
    print()


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze research result CSV files.")
    parser.add_argument(
        "--align_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_rerun.csv",
    )
    parser.add_argument(
        "--noalign_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument(
        "--best_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument("--topk", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    print_summary_table()
    print_scene_delta(args.align_csv, args.noalign_csv)
    print_top_cases(args.best_csv, args.topk)


if __name__ == "__main__":
    main()
