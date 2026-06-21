import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


RUNS = [
    {
        "method": "prediction_only",
        "recon_weight": 0.0,
        "pred_weight": 1.0,
        "output_csv": "outputs/fusion_dataset_scores_recon_pred_prediction_only.csv",
        "log_path": "outputs/research_logs/reconpred_component_prediction_only.log",
    },
    {
        "method": "reconstruction_only",
        "recon_weight": 1.0,
        "pred_weight": 0.0,
        "output_csv": "outputs/fusion_dataset_scores_recon_pred_reconstruction_only.csv",
        "log_path": "outputs/research_logs/reconpred_component_reconstruction_only.log",
    },
    {
        "method": "reconstruction_prediction",
        "recon_weight": 0.4,
        "pred_weight": 0.6,
        "output_csv": "outputs/fusion_dataset_scores_recon_pred_reconstruction_prediction.csv",
        "log_path": "outputs/research_logs/reconpred_component_reconstruction_prediction.log",
    },
]


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def parse_auc(text: str, log_path: Path) -> tuple[float, float]:
    micro = re.search(r"Recon\+Pred Human-only AUC: ([0-9.]+)", text)
    macro = re.search(r"Macro Recon\+Pred Human-only AUC: ([0-9.]+)", text)
    if micro is None or macro is None:
        raise RuntimeError(f"Could not parse AUC metrics from {log_path}")
    return float(micro.group(1)), float(macro.group(1))


def run_one(args: argparse.Namespace, run_cfg: dict) -> dict:
    command = [
        sys.executable,
        "fusion_eval_dataset_recon_pred.py",
        "--project_root",
        args.backend_root,
        "--tracks_csv",
        args.tracks_csv,
        "--mask_dir",
        args.mask_dir,
        "--pred_len",
        str(args.pred_len),
        "--recon_weight",
        str(run_cfg["recon_weight"]),
        "--pred_weight",
        str(run_cfg["pred_weight"]),
        "--model_name",
        args.model_name,
        "--scaler_name",
        args.scaler_name,
        "--macro",
        "--output_csv",
        run_cfg["output_csv"],
    ]

    log_path = Path(run_cfg["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running {run_cfg['method']}")
    print(f"Log: {log_path}")
    proc = subprocess.run(command, cwd=args.project_root, text=True, capture_output=True)

    log_text = "\n".join(
        [
            "=" * 80,
            run_cfg["method"],
            "Command: " + " ".join(command),
            "=" * 80,
            proc.stdout,
            "[stderr]",
            proc.stderr,
        ]
    )
    log_path.write_text(log_text, encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(f"{run_cfg['method']} failed with exit code {proc.returncode}. See {log_path}")

    micro_auc, macro_auc = parse_auc(proc.stdout, log_path)
    return {
        "method": run_cfg["method"],
        "recon_weight": run_cfg["recon_weight"],
        "pred_weight": run_cfg["pred_weight"],
        "micro_auc": micro_auc,
        "macro_auc": macro_auc,
        "output_csv": run_cfg["output_csv"],
        "log_path": str(log_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ReconPred prediction/reconstruction component ablation.")
    parser.add_argument("--project_root", default=".", help="Repository root.")
    parser.add_argument("--backend_root", default="highway_anomaly", help="ReconPred backend directory.")
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--model_name", default="transformer_recon_pred.pth")
    parser.add_argument("--scaler_name", default="scaler_recon_pred.pkl")
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--summary_csv", default="outputs/recon_pred_component_ablation_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.project_root = str(Path(args.project_root).resolve())
    project_root = Path(args.project_root)
    backend_root = project_root / args.backend_root

    require_path(project_root / "fusion_eval_dataset_recon_pred.py", "evaluation script")
    require_path(project_root / args.tracks_csv, "tracks csv")
    require_path(Path(args.mask_dir), "mask dir")
    require_path(backend_root / "checkpoints" / args.model_name, "checkpoint")
    require_path(backend_root / "checkpoints" / args.scaler_name, "scaler")

    summary = [run_one(args, run_cfg) for run_cfg in RUNS]

    summary_path = project_root / args.summary_csv
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\nSummary")
    print("method,recon_weight,pred_weight,micro_auc,macro_auc")
    for row in summary:
        print(
            f"{row['method']},{row['recon_weight']},{row['pred_weight']},"
            f"{row['micro_auc']:.4f},{row['macro_auc']:.4f}"
        )
    print(f"\nSaved summary to: {summary_path}")


if __name__ == "__main__":
    main()
