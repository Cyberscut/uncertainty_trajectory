"""Run the strict deterministic-vs-Gaussian future ReconPred experiment."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


MODES = ("future_mse_control", "future_gaussian")


def run(command: list[str], cwd: Path) -> None:
    print("=" * 100)
    print(" ".join(command))
    completed = subprocess.run(command, cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--feature_weights", default="equal")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    backend = root / "highway_anomaly"
    output = root / "outputs" / "probabilistic_future"
    output.mkdir(parents=True, exist_ok=True)
    tag_prefix = f"L{args.seq_len}_H{args.pred_len}"

    for mode in MODES:
        tag = f"{tag_prefix}_{mode}"
        if not args.skip_train:
            command = [
                sys.executable,
                "train_probabilistic_recon_pred.py",
                "--mode",
                mode,
                "--seq_len",
                str(args.seq_len),
                "--pred_len",
                str(args.pred_len),
            ]
            if args.cpu:
                command.append("--cpu")
            run(command, backend)

        for sigma, suffix in ((0.0, "raw"), (10.0, "smooth10")):
            command = [
                sys.executable,
                "eval_probabilistic_recon_pred.py",
                "--checkpoint",
                f"checkpoints/probabilistic_future/recon_pred_{tag}.pth",
                "--scaler",
                f"checkpoints/probabilistic_future/scaler_{tag}.pkl",
                "--tracks_csv",
                args.tracks_csv,
                "--mask_dir",
                args.mask_dir,
                "--sigma",
                str(sigma),
                "--feature_weights",
                args.feature_weights,
                "--output_csv",
                f"outputs/probabilistic_future/{tag}_{suffix}.csv",
                "--summary_json",
                f"outputs/probabilistic_future/{tag}_{suffix}.json",
            ]
            if args.cpu:
                command.append("--cpu")
            run(command, backend)

    rows = []
    for mode in MODES:
        tag = f"{tag_prefix}_{mode}"
        for suffix in ("raw", "smooth10"):
            summary = json.loads(
                (output / f"{tag}_{suffix}.json").read_text(encoding="utf-8")
            )
            for score_name, metrics in summary["scores"].items():
                row = {
                    "mode": mode,
                    "postprocess": suffix,
                    "score": score_name,
                }
                for protocol, values in metrics.items():
                    for metric, value in values.items():
                        row[f"{protocol}_{metric}"] = value
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output / f"{tag_prefix}_comparison.csv", index=False)
    print(table.to_string(index=False))

    control = table[
        (table["mode"] == "future_mse_control")
        & (table["postprocess"] == "raw")
        & (table["score"] == "pred_mu_mse")
    ].iloc[0]
    gaussian_rows = table[
        (table["mode"] == "future_gaussian")
        & (table["postprocess"] == "raw")
        & table["score"].isin(
            ["pred_mu_mse", "pred_standardized", "pred_nll", "pred_logvar"]
        )
    ].copy()
    gaussian_rows["delta_auc_vs_control"] = (
        gaussian_rows["global_micro_auc"] - control["global_micro_auc"]
    )
    gaussian_rows["delta_ap_vs_control"] = (
        gaussian_rows["global_micro_ap"] - control["global_micro_ap"]
    )
    diagnostics_path = (
        backend
        / "checkpoints"
        / "probabilistic_future"
        / f"diagnostics_{tag_prefix}_future_gaussian.json"
    )
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    decision = {
        "controlled_baseline": {
            "micro_auc": float(control["global_micro_auc"]),
            "micro_ap": float(control["global_micro_ap"]),
        },
        "gaussian_score_comparison": gaussian_rows[
            [
                "score",
                "global_micro_auc",
                "global_micro_ap",
                "delta_auc_vs_control",
                "delta_ap_vs_control",
            ]
        ].to_dict(orient="records"),
        "uncertainty_warnings": diagnostics["warnings"],
        "interpretation": (
            "Compare future_gaussian/pred_mu_mse against the deterministic "
            "control to isolate mean-prediction quality. Then compare "
            "standardized and NLL scores to measure whether sigma adds value."
        ),
    }
    (output / f"{tag_prefix}_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
