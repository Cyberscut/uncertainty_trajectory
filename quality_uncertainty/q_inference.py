from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .config import QualityAuditConfig
from .q_features import calculate_q_features
from .q_model import TrajectoryQualityNetwork


def load_q_model(cfg: QualityAuditConfig):
    checkpoint = torch.load(
        cfg.q_checkpoint_dir / "trajectory_quality_network.pth",
        map_location="cpu",
        weights_only=False,
    )
    scaler = np.load(cfg.q_checkpoint_dir / "q_feature_scaler.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrajectoryQualityNetwork(checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, scaler["mean"], scaler["std"], device


@torch.no_grad()
def predict_track_quality(
    tracks: pd.DataFrame,
    cfg: QualityAuditConfig,
    model,
    mean: np.ndarray,
    std: np.ndarray,
    device,
) -> pd.DataFrame:
    data = tracks.sort_values(
        ["video_name", "track_id", "frame_index"]
    ).reset_index(drop=True).copy()
    data["local_density"] = data.groupby(["video_name", "frame_index"])[
        "track_id"
    ].transform("nunique")
    rows = []
    length = cfg.q_sequence_length
    for (video, track_id), track in data.groupby(
        ["video_name", "track_id"], sort=False
    ):
        track = track.reset_index(drop=True)
        count = len(track)
        if count < length:
            continue
        ages = np.arange(1, count + 1, dtype=np.float32)
        features = calculate_q_features(
            track["frame_index"].to_numpy(dtype=np.int32),
            track[["cx", "cy", "w", "h"]].to_numpy(dtype=np.float32),
            track["score"].to_numpy(dtype=np.float32),
            ages,
            track["local_density"].to_numpy(dtype=np.float32),
            cfg.frame_width,
            cfg.frame_height,
        )
        starts = list(range(0, count - length + 1, cfg.stride))
        final_start = count - length
        if starts[-1] != final_start:
            starts.append(final_start)
        windows = np.asarray(
            [features[start : start + length] for start in starts],
            dtype=np.float32,
        )
        windows = (windows - mean) / std
        output = model(torch.from_numpy(windows).to(device))
        q_motion = output["q_motion"].cpu().numpy()
        q_geometry = output["q_geometry"].cpu().numpy()
        motion_sum = np.zeros(count, dtype=np.float32)
        geometry_sum = np.zeros(count, dtype=np.float32)
        observation_count = np.zeros(count, dtype=np.float32)
        for index, start in enumerate(starts):
            motion_sum[start : start + length] += q_motion[index]
            geometry_sum[start : start + length] += q_geometry[index]
            observation_count[start : start + length] += 1
        observation_count = np.maximum(observation_count, 1)
        rows.append(
            pd.DataFrame(
                {
                    "video_name": str(video),
                    "frame_index": track["frame_index"].to_numpy(dtype=int),
                    "track_id": str(track_id),
                    "q_motion": motion_sum / observation_count,
                    "q_geometry": geometry_sum / observation_count,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
