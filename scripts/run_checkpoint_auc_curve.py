import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


MICRO_RE = re.compile(r"ReconPred V2 Multi-scale Human-only AUC:\s*([0-9.]+)")
MACRO_RE = re.compile(r"Macro ReconPred V2 Multi-scale Human-only AUC:\s*([0-9.]+)")


def run(cmd, cwd, capture=False):
    print("=" * 80)
    print("Running:", " ".join(cmd))
    print("=" * 80)
    completed = subprocess.run(cmd, cwd=cwd, text=True, capture_output=capture)
    if capture:
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    return completed


def parse_auc(text):
    micro_match = MICRO_RE.search(text)
    macro_match = MACRO_RE.search(text)
    micro = float(micro_match.group(1)) if micro_match else None
    macro = float(macro_match.group(1)) if macro_match else None
    return micro, macro


def main():
    parser = argparse.ArgumentParser(description="Train a single ReconPred scale and evaluate AUC across saved checkpoints.")
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--pred_len", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=999)
    parser.add_argument("--recon_weight", type=float, default=0.4)
    parser.add_argument("--pred_weight", type=float, default=0.6)
    parser.add_argument("--project_root", type=str, default="highway_anomaly")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument("--mask_dir", type=str, default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask")
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    checkpoint_dir = repo_root / "highway_anomaly" / "checkpoints"
    scaler_path = checkpoint_dir / f"scaler_recon_pred_v2_L{args.seq_len}_H{args.pred_len}.pkl"

    if not args.skip_train:
        train_cmd = [
            sys.executable,
            "highway_anomaly/train_recon_pred_scale_v2.py",
            "--seq_len",
            str(args.seq_len),
            "--pred_len",
            str(args.pred_len),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
            "--recon_weight",
            str(args.recon_weight),
            "--pred_weight",
            str(args.pred_weight),
            "--save_every",
            str(args.save_every),
        ]
        run(train_cmd, repo_root)

    results = []
    for epoch in range(args.save_every, args.epochs + 1, args.save_every):
        model_path = checkpoint_dir / f"transformer_recon_pred_v2_L{args.seq_len}_H{args.pred_len}_epoch{epoch:03d}.pth"
        if not model_path.exists():
            continue

        output_csv = (
            f"outputs/fusion_dataset_scores_recon_pred_v2_L{args.seq_len}_H{args.pred_len}_"
            f"epoch{epoch:03d}_noalign.csv"
        )
        eval_cmd = [
            sys.executable,
            "fusion_eval_dataset_recon_pred_multiscale_v2.py",
            "--project_root",
            args.project_root,
            "--tracks_csv",
            args.tracks_csv,
            "--mask_dir",
            args.mask_dir,
            "--scales",
            f"{args.seq_len}x{args.pred_len}",
            "--model_path",
            str(model_path.relative_to(repo_root / args.project_root)),
            "--scaler_path",
            str(scaler_path.relative_to(repo_root / args.project_root)),
            "--macro",
            "--output_csv",
            output_csv,
        ]
        completed = run(eval_cmd, repo_root, capture=True)
        micro, macro = parse_auc(completed.stdout)
        results.append({"epoch": epoch, "micro": micro, "macro": macro})

    summary_path = repo_root / "outputs" / f"checkpoint_auc_curve_L{args.seq_len}_H{args.pred_len}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "micro", "macro"])
        writer.writeheader()
        writer.writerows(results)

    print()
    print("== Checkpoint AUC Curve ==")
    print("epoch\tmicro\tmacro")
    for row in results:
        print(f"{row['epoch']}\t{row['micro']:.4f}\t{row['macro']:.4f}")

    if results:
        best_micro = max(results, key=lambda x: x["micro"])
        best_macro = max(results, key=lambda x: x["macro"])
        print()
        print(
            f"best_micro_epoch={best_micro['epoch']}, "
            f"best_micro={best_micro['micro']:.4f}"
        )
        print(
            f"best_macro_epoch={best_macro['epoch']}, "
            f"best_macro={best_macro['macro']:.4f}"
        )
    print(f"saved_summary={summary_path}")


if __name__ == "__main__":
    main()
