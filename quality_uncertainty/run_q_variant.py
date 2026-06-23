from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import QualityAuditConfig
from .evaluate_q_variant import evaluate_variant
from .train_q_variant import train_variant, variant_paths


def import_frozen_v1(cfg: QualityAuditConfig) -> dict:
    checkpoint_dir, output_dir = variant_paths(cfg, "v1", 42)
    target_checkpoint = checkpoint_dir / "model.pth"
    target_scaler = checkpoint_dir / "feature_scaler.npz"
    if not target_checkpoint.exists():
        source = torch.load(
            cfg.q_checkpoint_dir / "trajectory_quality_network.pth",
            map_location="cpu",
            weights_only=False,
        )
        mapped = {}
        for key, value in source["model_state"].items():
            if key.startswith("temporal.") or key.startswith("gru."):
                mapped[f"encoder.{key}"] = value
            else:
                mapped[key] = value
        torch.save(
            {
                "model_state": mapped,
                "input_dim": source["input_dim"],
                "version": "v1",
                "seed": 42,
                "epoch": source["epoch"],
                "validation": source["validation"],
                "frozen_source": str(
                    cfg.q_checkpoint_dir / "trajectory_quality_network.pth"
                ),
            },
            target_checkpoint,
        )
        scaler = np.load(cfg.q_checkpoint_dir / "q_feature_scaler.npz")
        np.savez(
            target_scaler, mean=scaler["mean"], std=scaler["std"]
        )
    summary = {
        "version": "v1",
        "seed": 42,
        "frozen": True,
        "checkpoint": str(target_checkpoint),
        "scaler": str(target_scaler),
        "best_validation": torch.load(
            target_checkpoint, map_location="cpu", weights_only=False
        )["validation"],
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def choose_v6_backbone(cfg: QualityAuditConfig) -> str:
    candidates = []
    for version in ("v1", "v2", "v3"):
        _, output_dir = variant_paths(cfg, version, 42)
        path = output_dir / "training_summary.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Train/evaluate {version} seed 42 before v6."
            )
        summary = json.loads(path.read_text(encoding="utf-8"))
        validation = summary["best_validation"]
        candidates.append(
            {
                "version": version,
                "ranking_accuracy": float(
                    validation["ranking_accuracy"]
                ),
                "spearman_strength": abs(
                    float(validation["severity_spearman"])
                ),
                "negative_loss": -float(validation["loss"]),
            }
        )
    for metric in ("ranking_accuracy", "spearman_strength", "negative_loss"):
        ordered = sorted(candidates, key=lambda row: row[metric])
        for rank, row in enumerate(ordered, start=1):
            row.setdefault("rank_sum", 0)
            row["rank_sum"] += rank
    return max(candidates, key=lambda row: row["rank_sum"])["version"]


def run(
    version: str,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    evaluate: bool,
) -> dict:
    cfg = QualityAuditConfig()
    if version == "v1" and seed == 42:
        training = import_frozen_v1(cfg)
    else:
        backbone = choose_v6_backbone(cfg) if version == "v6" else "v1"
        training = train_variant(
            cfg,
            version,
            seed,
            v6_backbone=backbone,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
        )
    evaluation = evaluate_variant(cfg, version, seed) if evaluate else None
    return {"training": training, "evaluation": evaluation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version", required=True, choices=("v1", "v2", "v3", "v4", "v5", "v6")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.version,
                args.seed,
                args.epochs,
                args.patience,
                args.batch_size,
                not args.no_eval,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
