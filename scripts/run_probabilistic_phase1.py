"""Run the three-model phase-1 uncertainty experiment without touching legacy files."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


MODES = ("mse", "gaussian_scratch", "gaussian_warmstart")


def run(command: list[str], cwd: Path) -> None:
    print("=" * 100)
    print(" ".join(command))
    completed = subprocess.run(command, cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run phase-1 probabilistic trajectory experiments.")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    backend = root / "highway_anomaly"
    output_dir = root / "outputs" / "probabilistic"
    output_dir.mkdir(parents=True, exist_ok=True)

    for mode in MODES:
        if not args.skip_train:
            command = [sys.executable, "train_probabilistic.py", "--mode", mode]
            if args.cpu:
                command.append("--cpu")
            run(command, backend)

        checkpoint = f"checkpoints/probabilistic/trajectory_ae_{mode}.pth"
        scaler = f"checkpoints/probabilistic/scaler_trajectory_ae_{mode}.pkl"
        command = [
            sys.executable,
            "eval_probabilistic.py",
            "--checkpoint",
            checkpoint,
            "--scaler",
            scaler,
            "--tracks_csv",
            args.tracks_csv,
            "--mask_dir",
            args.mask_dir,
            "--output_csv",
            f"outputs/probabilistic/{mode}_frame_scores.csv",
            "--summary_json",
            f"outputs/probabilistic/{mode}_summary.json",
        ]
        if args.cpu:
            command.append("--cpu")
        run(command, backend)

    summaries = {}
    for mode in MODES:
        path = output_dir / f"{mode}_summary.json"
        summaries[mode] = json.loads(path.read_text(encoding="utf-8"))

    baseline = summaries["mse"]["raw"]
    rows = []
    for mode in MODES:
        raw = summaries[mode]["raw"]
        smooth = summaries[mode]["legacy_smoothed"]
        rows.append(
            {
                "mode": mode,
                "raw_micro_auc": raw["micro_auc"],
                "raw_macro_auc": raw["macro_auc"],
                "raw_micro_ap": raw["micro_ap"],
                "raw_macro_ap": raw["macro_ap"],
                "smooth_micro_auc": smooth["micro_auc"],
                "smooth_macro_auc": smooth["macro_auc"],
                "smooth_micro_ap": smooth["micro_ap"],
                "smooth_macro_ap": smooth["macro_ap"],
                "delta_raw_micro_auc_vs_mse": raw["micro_auc"] - baseline["micro_auc"],
                "delta_raw_micro_ap_vs_mse": raw["micro_ap"] - baseline["micro_ap"],
            }
        )

    import pandas as pd

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "phase1_comparison.csv", index=False)
    print(table.to_string(index=False))

    warm = table[table["mode"] == "gaussian_warmstart"].iloc[0]
    scratch = table[table["mode"] == "gaussian_scratch"].iloc[0]
    auc_gain = float(warm["delta_raw_micro_auc_vs_mse"])
    ap_gain = float(warm["delta_raw_micro_ap_vs_mse"])
    other_drop_ok = (auc_gain >= 0.005 and ap_gain >= -0.005) or (
        ap_gain >= 0.005 and auc_gain >= -0.005
    )
    warm_not_worse = (
        warm["raw_micro_auc"] >= scratch["raw_micro_auc"]
        and warm["raw_micro_ap"] >= scratch["raw_micro_ap"]
    )
    decision = {
        "metric_gain_rule_passed": bool(other_drop_ok),
        "warmstart_not_worse_than_scratch": bool(warm_not_worse),
        "raw_micro_auc_gain": auc_gain,
        "raw_micro_ap_gain": ap_gain,
        "note": "Uncertainty diagnostic warnings must also be reviewed before advancing.",
    }
    (output_dir / "phase1_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

