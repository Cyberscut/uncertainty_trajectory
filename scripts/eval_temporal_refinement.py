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


def apply_max_filter(df: pd.DataFrame, score_col: str, size: int) -> pd.DataFrame:
    cur = df.copy()
    out = []
    for _, g in cur.groupby("video_name", sort=False):
        scores = g[score_col].to_numpy(dtype=np.float32)
        smooth = scipy.ndimage.maximum_filter1d(scores, size=size, mode="nearest")
        gg = g.copy()
        gg[score_col] = smooth
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def apply_hybrid(df: pd.DataFrame, score_col: str, max_size: int, sigma: float) -> pd.DataFrame:
    cur = apply_max_filter(df, score_col, max_size)
    return apply_gaussian(cur, score_col, sigma)


def main():
    parser = argparse.ArgumentParser(description="Evaluate temporal refinement on frame-level anomaly scores.")
    parser.add_argument(
        "--input_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_noalign.csv",
    )
    parser.add_argument(
        "--gaussian_sigmas",
        default="1,2,3,5",
    )
    parser.add_argument(
        "--max_sizes",
        default="3,5,9,15,31",
    )
    parser.add_argument(
        "--output_csv",
        default="outputs/fusion_dataset_scores_recon_pred_v2c_best_temporal_refine.csv",
    )
    args = parser.parse_args()

    path = Path(args.input_csv)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    score_col = detect_score_column(df)

    best_df = df.copy()
    best_name = "baseline"
    best_param = "0"
    best_micro, best_macro = evaluate(best_df, score_col)

    print("strategy\tparam\tmicro\tmacro")
    print(f"baseline\t0\t{best_micro:.4f}\t{best_macro:.4f}")

    gaussian_sigmas = [float(x.strip()) for x in args.gaussian_sigmas.split(",") if x.strip()]
    max_sizes = [int(x.strip()) for x in args.max_sizes.split(",") if x.strip()]

    for sigma in gaussian_sigmas:
        cur = apply_gaussian(df, score_col, sigma)
        micro, macro = evaluate(cur, score_col)
        print(f"gaussian\t{sigma:g}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "gaussian", f"{sigma:g}", micro, macro

    for size in max_sizes:
        cur = apply_max_filter(df, score_col, size)
        micro, macro = evaluate(cur, score_col)
        print(f"max_filter\t{size}\t{micro:.4f}\t{macro:.4f}")
        if micro > best_micro or (abs(micro - best_micro) < 1e-8 and macro > best_macro):
            best_df, best_name, best_param, best_micro, best_macro = cur, "max_filter", f"{size}", micro, macro

        for sigma in (1.0, 2.0, 3.0):
            cur2 = apply_hybrid(df, score_col, size, sigma)
            micro2, macro2 = evaluate(cur2, score_col)
            print(f"max_then_gaussian\t{size}:{sigma:g}\t{micro2:.4f}\t{macro2:.4f}")
            if micro2 > best_micro or (abs(micro2 - best_micro) < 1e-8 and macro2 > best_macro):
                best_df, best_name, best_param, best_micro, best_macro = cur2, "max_then_gaussian", f"{size}:{sigma:g}", micro2, macro2

    print()
    print(f"best_strategy={best_name}")
    print(f"best_param={best_param}")
    print(f"best_micro={best_micro:.4f}")
    print(f"best_macro={best_macro:.4f}")

    best_df.to_csv(args.output_csv, index=False)
    print(f"saved_best_csv={args.output_csv}")


if __name__ == "__main__":
    main()
