import subprocess
import sys
from pathlib import Path


def run(cmd, cwd):
    print("=" * 80)
    print("Running:", " ".join(cmd))
    print("=" * 80)
    completed = subprocess.run(cmd, cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    variants = [
        (
            "macro_best",
            "outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_l20e40_l32e40_noalign.csv",
            "outputs/fusion_dataset_scores_recon_pred_v2c_macro_best_combined_refine.csv",
        ),
        (
            "micro_best",
            "outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_l20e50_l32e40_noalign.csv",
            "outputs/fusion_dataset_scores_recon_pred_v2c_micro_best_combined_refine.csv",
        ),
    ]

    for tag, input_csv, output_csv in variants:
        print(f"\n== Variant: {tag} ==")
        run(
            [
                sys.executable,
                "scripts/eval_combined_refinement.py",
                "--input_csv",
                input_csv,
                "--output_csv",
                output_csv,
            ],
            repo_root,
        )

    print()
    print("Finished checkpoint refinement evaluation.")


if __name__ == "__main__":
    main()
