import argparse
from pathlib import Path

from fusion_eval_dataset_recon_pred_multiscale_v2 import evaluate_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ReconPred V2b anchor-long backend. "
            "This version reuses the frozen V1 L20/H5 checkpoint as anchor "
            "and the V2 L32/H8 checkpoint as long-scale evidence."
        )
    )
    parser.add_argument("--project_root", type=str, default="highway_anomaly")
    parser.add_argument("--tracks_csv", type=str, default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        type=str,
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--scales", type=str, default="20x5,32x8")
    parser.add_argument("--score_space", choices=["norm", "raw"], default="norm")
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--track_percentile", type=float, default=80.0)
    parser.add_argument("--lifecycle_align", action="store_true")
    parser.add_argument("--lifecycle_track_quantile", type=float, default=0.9)
    parser.add_argument("--macro", action="store_true")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="outputs/fusion_dataset_scores_recon_pred_v2b_L20_L32_align.csv",
    )
    args = parser.parse_args()
    args.v2b_anchor_long = True
    return args


if __name__ == "__main__":
    evaluate_dataset(parse_args())
