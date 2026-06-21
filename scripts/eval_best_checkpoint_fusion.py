import argparse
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
    parser = argparse.ArgumentParser(description="Evaluate V2c fusion with selected L20 and L32 checkpoints.")
    parser.add_argument("--l32_epoch", type=int, default=40)
    parser.add_argument("--mask_dir", type=str, default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument("--project_root", type=str, default="highway_anomaly")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    l32_model = f"checkpoints/transformer_recon_pred_v2_L32_H8_epoch{args.l32_epoch:03d}.pth"
    l32_scaler = "checkpoints/scaler_recon_pred_v2_L32_H8.pkl"

    variants = [
        ("l20e40_l32e40", 40),
        ("l20e50_l32e40", 50),
    ]

    for tag, l20_epoch in variants:
        l20_model = f"checkpoints/transformer_recon_pred_v2_L20_H5_epoch{l20_epoch:03d}.pth"
        l20_scaler = "checkpoints/scaler_recon_pred_v2_L20_H5.pkl"
        v2b_csv = f"outputs/fusion_dataset_scores_recon_pred_v2b_{tag}_noalign.csv"
        v2c_csv = f"outputs/fusion_dataset_scores_recon_pred_v2c_weighted_03_07_{tag}_noalign.csv"
        model_map = f"20x5={l20_model},32x8={l32_model}"
        scaler_map = f"20x5={l20_scaler},32x8={l32_scaler}"

        run(
            [
                sys.executable,
                "fusion_eval_dataset_recon_pred_multiscale_v2.py",
                "--project_root",
                args.project_root,
                "--tracks_csv",
                args.tracks_csv,
                "--mask_dir",
                args.mask_dir,
                "--scales",
                "20x5,32x8",
                "--model_path_map",
                model_map,
                "--scaler_path_map",
                scaler_map,
                "--macro",
                "--output_csv",
                v2b_csv,
            ],
            repo_root,
        )
        run(
            [
                sys.executable,
                "fusion_eval_dataset_recon_pred_v2c_fusion_ablation.py",
                "--input_csv",
                v2b_csv,
                "--fusion_mode",
                "weighted",
                "--l20_weight",
                "0.3",
                "--l32_weight",
                "0.7",
                "--macro",
                "--output_csv",
                v2c_csv,
            ],
            repo_root,
        )

    print()
    print("Finished best-checkpoint fusion evaluation.")


if __name__ == "__main__":
    main()
