import argparse
import csv
import subprocess
import sys
from pathlib import Path


VARIANTS = [
    {
        "method": "reconstruction_head",
        "tag": "abl_recon_head",
        "recon_weight": 1.0,
        "pred_weight": 0.0,
    },
    {
        "method": "prediction_head",
        "tag": "abl_pred_head",
        "recon_weight": 0.0,
        "pred_weight": 1.0,
    },
    {
        "method": "reconstruction_prediction_heads",
        "tag": "abl_recon_pred_heads",
        "recon_weight": 0.4,
        "pred_weight": 0.6,
    },
]


def run(cmd: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(cmd))
    print("Log:", log_path)
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    log_path.write_text(
        "\n".join(
            [
                "=" * 80,
                "Command: " + " ".join(cmd),
                "=" * 80,
                proc.stdout,
                "[stderr]",
                proc.stderr,
            ]
        ),
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}. See {log_path}")


def checkpoint_name(seq_len: int, pred_len: int, tag: str, epoch: int) -> str:
    return f"transformer_recon_pred_v2_L{seq_len}_H{pred_len}_{tag}_epoch{epoch:03d}.pth"


def scaler_name(seq_len: int, pred_len: int, tag: str) -> str:
    return f"scaler_recon_pred_v2_L{seq_len}_H{pred_len}_{tag}.pkl"


def parse_summary(summary_path: Path) -> dict[str, dict[str, str]]:
    rows = {}
    with summary_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["method"]] = row
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train true head-ablation checkpoints and evaluate them under the final optimized pipeline."
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--eval_epoch", type=int, default=40)
    parser.add_argument("--patience", type=int, default=999, help="Large default keeps all epochs for fair epoch comparison.")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--summary_csv", default="outputs/true_head_ablation_train_eval_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.project_root).resolve()
    py = sys.executable

    all_rows = []
    for variant in VARIANTS:
        tag = variant["tag"]
        if not args.skip_train:
            for seq_len, pred_len in [(20, 5), (32, 8)]:
                run(
                    [
                        py,
                        "train_recon_pred_scale_v2.py",
                        "--seq_len",
                        str(seq_len),
                        "--pred_len",
                        str(pred_len),
                        "--epochs",
                        str(args.epochs),
                        "--patience",
                        str(args.patience),
                        "--recon_weight",
                        str(variant["recon_weight"]),
                        "--pred_weight",
                        str(variant["pred_weight"]),
                        "--save_every",
                        str(args.eval_epoch),
                        "--tag",
                        tag,
                    ],
                    repo_root / "highway_anomaly",
                    repo_root / f"outputs/research_logs/train_{tag}_L{seq_len}_H{pred_len}.log",
                )

        summary_path = repo_root / f"outputs/fullopt_{tag}_summary.csv"
        run(
            [
                py,
                "scripts/run_recon_pred_fullopt_head_ablation.py",
                "--project_root",
                str(repo_root),
                "--tracks_csv",
                args.tracks_csv,
                "--mask_dir",
                args.mask_dir,
                "--l20_model_name",
                checkpoint_name(20, 5, tag, args.eval_epoch),
                "--l20_scaler_name",
                scaler_name(20, 5, tag),
                "--l32_model_name",
                checkpoint_name(32, 8, tag, args.eval_epoch),
                "--l32_scaler_name",
                scaler_name(32, 8, tag),
                "--single_variant_name",
                variant["method"],
                "--single_recon_weight",
                str(variant["recon_weight"]),
                "--single_pred_weight",
                str(variant["pred_weight"]),
                "--summary_csv",
                str(summary_path.relative_to(repo_root)),
            ],
            repo_root,
            repo_root / f"outputs/research_logs/eval_{tag}_fullopt.log",
        )

        row = parse_summary(summary_path)[variant["method"]]
        all_rows.append(
            {
                "method": variant["method"],
                "train_recon_weight": variant["recon_weight"],
                "train_pred_weight": variant["pred_weight"],
                "eval_recon_weight": variant["recon_weight"],
                "eval_pred_weight": variant["pred_weight"],
                "base_v2c_micro_auc": row["base_v2c_micro_auc"],
                "base_v2c_macro_auc": row["base_v2c_macro_auc"],
                "final_micro_auc": row["final_micro_auc"],
                "final_macro_auc": row["final_macro_auc"],
            }
        )

    out_path = repo_root / args.summary_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nTrue Head Ablation Summary")
    print("method,base_micro,base_macro,final_micro,final_macro")
    for row in all_rows:
        print(
            f"{row['method']},{float(row['base_v2c_micro_auc']):.4f},"
            f"{float(row['base_v2c_macro_auc']):.4f},"
            f"{float(row['final_micro_auc']):.4f},{float(row['final_macro_auc']):.4f}"
        )
    print(f"\nSaved summary to: {out_path}")


if __name__ == "__main__":
    main()
