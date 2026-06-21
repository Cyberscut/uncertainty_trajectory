import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def normalize(values):
    values = np.nan_to_num(values.astype(np.float32))
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax - vmin > 1e-6:
        return (values - vmin) / (vmax - vmin)
    return np.zeros_like(values)


def macro_auc(df, score):
    scene_aucs = []
    for _scene_id, group in df.groupby(df["video_name"].astype(str).str.split("_").str[0]):
        y = group["gt"].to_numpy(dtype=np.float32)
        s = score[group.index.to_numpy()]
        if len(np.unique(y)) >= 2:
            scene_aucs.append(roc_auc_score(y, s))
    return float(np.mean(scene_aucs)) if scene_aucs else float("nan")


def sweep_one(csv_path, weights):
    df = pd.read_csv(csv_path)
    l20 = df["score_L20_H5"].to_numpy(dtype=np.float32)
    l32 = df["score_L32_H8"].to_numpy(dtype=np.float32)
    y = df["gt"].to_numpy(dtype=np.float32)
    rows = []
    for w20 in weights:
        fused = w20 * l20 + (1.0 - w20) * l32
        fused = normalize(fused)
        rows.append(
            {
                "l20_weight": w20,
                "l32_weight": 1.0 - w20,
                "micro": roc_auc_score(y, fused),
                "macro": macro_auc(df, fused),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Sweep V2c weights for checkpoint-selected L20/L32 scores.")
    parser.add_argument("--output_csv", type=str, default="outputs/checkpoint_fusion_weight_sweep.csv")
    args = parser.parse_args()

    variants = [
        ("l20e40_l32e40", "outputs/fusion_dataset_scores_recon_pred_v2b_l20e40_l32e40_noalign.csv"),
        ("l20e50_l32e40", "outputs/fusion_dataset_scores_recon_pred_v2b_l20e50_l32e40_noalign.csv"),
    ]
    weights = [0.1, 0.2, 0.3, 0.4, 0.5]
    all_rows = []

    print("variant\tl20_weight\tl32_weight\tmicro\tmacro")
    for variant, csv_path in variants:
        rows = sweep_one(csv_path, weights)
        for row in rows:
            row["variant"] = variant
            all_rows.append(row)
            print(
                f"{variant}\t{row['l20_weight']:.1f}\t{row['l32_weight']:.1f}\t"
                f"{row['micro']:.4f}\t{row['macro']:.4f}"
            )

    best_micro = max(all_rows, key=lambda row: row["micro"])
    best_macro = max(all_rows, key=lambda row: row["macro"])
    print()
    print(
        "best_micro="
        f"{best_micro['variant']} w20={best_micro['l20_weight']:.1f} "
        f"micro={best_micro['micro']:.4f} macro={best_micro['macro']:.4f}"
    )
    print(
        "best_macro="
        f"{best_macro['variant']} w20={best_macro['l20_weight']:.1f} "
        f"micro={best_macro['micro']:.4f} macro={best_macro['macro']:.4f}"
    )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output_path, index=False)
    print(f"saved_summary={output_path}")


if __name__ == "__main__":
    main()
