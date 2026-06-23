from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class QualityAuditConfig:
    tracks_csv: Path = ROOT / "outputs" / "human_tracks.csv"
    mask_dir: Path = Path(
        r"D:\scut_project\datasets\shanghaitech\shanghaitech"
        r"\testing\test_frame_mask"
    )
    frames_dir: Path = Path(
        r"D:\scut_project\datasets\shanghaitech\shanghaitech"
        r"\testing\frames"
    )
    project_root: Path = ROOT / "highway_anomaly"
    output_dir: Path = ROOT / "quality_uncertainty" / "outputs"
    legacy_reference_csv: Path = (
        ROOT
        / "outputs"
        / "fusion_dataset_scores_optabl_v2c_weighted_03_07_"
        "l20e40_l32e40_noalign.csv"
    )

    smooth_window: int = 5
    score_sigma: float = 10.0
    stride: int = 5
    l20_weight: float = 0.3
    l32_weight: float = 0.7
    interpolation_max_gap: int = 10
    gap_neighborhood: int = 10

    @property
    def scales(self) -> tuple[tuple[int, int, str, str], ...]:
        return (
            (
                20,
                5,
                "transformer_recon_pred_v2_L20_H5_epoch040.pth",
                "scaler_recon_pred_v2_L20_H5.pkl",
            ),
            (
                32,
                8,
                "transformer_recon_pred_v2_L32_H8_epoch040.pth",
                "scaler_recon_pred_v2_L32_H8.pkl",
            ),
        )
