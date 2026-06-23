from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import QualityAuditConfig


def compare(cfg: QualityAuditConfig) -> pd.DataFrame:
    root = cfg.output_dir / "q_variants"
    rows = []
    for evaluation_path in sorted(root.glob("q_v*/seed_*/evaluation_summary.json")):
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        training_path = evaluation_path.with_name("training_summary.json")
        training = json.loads(training_path.read_text(encoding="utf-8"))
        validation = training["best_validation"]
        result = evaluation["results"]["sota_plus_q"]
        benchmark = training.get("benchmark", {})
        rows.append(
            {
                "version": evaluation["version"],
                "seed": evaluation["seed"],
                "val_loss": validation["loss"],
                "val_ranking_accuracy": validation["ranking_accuracy"],
                "val_severity_spearman": validation["severity_spearman"],
                "micro_auc": result["micro_auc"],
                "micro_ap": result["micro_ap"],
                "macro_auc": result["macro_auc"],
                "macro_ap": result["macro_ap"],
                "low_quality_normal_fpr": result[
                    "low_quality_normal_fpr"
                ],
                "low_quality_true_anomaly_recall": result[
                    "low_quality_true_anomaly_recall"
                ],
                "parameter_count": benchmark.get("parameter_count"),
                "milliseconds_per_sequence": benchmark.get(
                    "milliseconds_per_sequence"
                ),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["version", "seed"])
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / "variant_results.csv", index=False)
    if len(frame):
        aggregate = (
            frame.groupby("version")
            .agg(
                seeds=("seed", "count"),
                micro_auc_mean=("micro_auc", "mean"),
                micro_auc_std=("micro_auc", "std"),
                micro_ap_mean=("micro_ap", "mean"),
                micro_ap_std=("micro_ap", "std"),
                macro_auc_mean=("macro_auc", "mean"),
                macro_ap_mean=("macro_ap", "mean"),
                low_quality_recall_mean=(
                    "low_quality_true_anomaly_recall",
                    "mean",
                ),
                parameter_count=("parameter_count", "first"),
                milliseconds_per_sequence=(
                    "milliseconds_per_sequence",
                    "first",
                ),
            )
            .reset_index()
        )
        aggregate.to_csv(root / "variant_aggregate.csv", index=False)
        print(aggregate.to_string(index=False))
    return frame


if __name__ == "__main__":
    compare(QualityAuditConfig())
