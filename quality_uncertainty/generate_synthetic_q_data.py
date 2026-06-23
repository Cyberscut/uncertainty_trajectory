from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import QualityAuditConfig
from .q_features import Q_FEATURE_NAMES, calculate_q_features
from .synthetic_degradation import (
    DEGRADATION_TYPES,
    SEVERITY_NAMES,
    apply_degradation,
    branch_mask,
)


RAW_COLUMNS = (
    "frame_index",
    "track_id",
    "cx",
    "cy",
    "w",
    "h",
    "detector_score",
)


def load_normal_training_tracks(path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, usecols=range(7))
    raw.columns = RAW_COLUMNS
    raw["track_id"] = raw["track_id"].astype(str)
    raw["video_name"] = raw["track_id"].str.rsplit("_", n=1).str[0]
    raw["frame_index"] = raw["frame_index"].astype(int)
    density = (
        raw.groupby(["video_name", "frame_index"])["track_id"]
        .nunique()
        .rename("local_density")
    )
    return (
        raw.join(density, on=["video_name", "frame_index"])
        .sort_values(["video_name", "track_id", "frame_index"])
        .reset_index(drop=True)
    )


def split_videos(videos: np.ndarray, seed: int = 42) -> tuple[set[str], set[str]]:
    rng = np.random.default_rng(seed)
    ordered = np.asarray(sorted(videos.astype(str)))
    rng.shuffle(ordered)
    split = int(round(len(ordered) * 0.9))
    return set(ordered[:split]), set(ordered[split:])


def collect_anchors(
    tracks: pd.DataFrame,
    videos: set[str],
    length: int,
    stride: int,
    max_anchors: int,
    seed: int,
) -> list[tuple[str, str, int]]:
    anchors = []
    subset = tracks[tracks["video_name"].isin(videos)]
    for (video, track_id), track in subset.groupby(
        ["video_name", "track_id"], sort=False
    ):
        if len(track) < length:
            continue
        for start in range(0, len(track) - length + 1, stride):
            anchors.append((str(video), str(track_id), start))
    rng = np.random.default_rng(seed)
    rng.shuffle(anchors)
    return anchors[:max_anchors]


def build_split(
    tracks: pd.DataFrame,
    anchors: list[tuple[str, str, int]],
    cfg: QualityAuditConfig,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    grouped = {
        (str(video), str(track_id)): group.reset_index(drop=True)
        for (video, track_id), group in tracks.groupby(
            ["video_name", "track_id"], sort=False
        )
    }
    video_tracks: dict[str, list[str]] = {}
    for video, track_id in grouped:
        video_tracks.setdefault(video, []).append(track_id)

    count, variants, length, dim = (
        len(anchors),
        len(SEVERITY_NAMES),
        cfg.q_sequence_length,
        len(Q_FEATURE_NAMES),
    )
    inputs = np.zeros((count, variants, length, dim), dtype=np.float32)
    interpolated = np.zeros((count, variants, length), dtype=bool)
    gap_length = np.zeros((count, variants, length), dtype=np.int16)
    anchor_distance = np.zeros((count, variants, length), dtype=np.int16)
    degradation = np.empty(count, dtype="<U32")
    videos = np.empty(count, dtype="<U32")
    track_ids = np.empty(count, dtype="<U64")
    start_frames = np.zeros(count, dtype=np.int32)
    masks = np.zeros((count, 2), dtype=np.float32)

    for anchor_index, (video, track_id, start) in enumerate(anchors):
        track = grouped[(video, track_id)]
        window = track.iloc[start : start + length]
        frames = window["frame_index"].to_numpy(dtype=np.int32)
        boxes = window[["cx", "cy", "w", "h"]].to_numpy(dtype=np.float32)
        scores = window["detector_score"].to_numpy(dtype=np.float32)
        density = window["local_density"].to_numpy(dtype=np.float32)
        kind = DEGRADATION_TYPES[anchor_index % len(DEGRADATION_TYPES)]
        degradation_seed = int(rng.integers(0, 2**31 - 1))

        donor_boxes = None
        candidates = [
            value
            for value in video_tracks.get(video, [])
            if value != track_id and len(grouped[(video, value)]) >= length
        ]
        if candidates:
            donor = grouped[(video, str(rng.choice(candidates)))]
            donor_start = int(rng.integers(0, len(donor) - length + 1))
            donor_boxes = donor.iloc[
                donor_start : donor_start + length
            ][["cx", "cy", "w", "h"]].to_numpy(dtype=np.float32)

        for severity in range(variants):
            severity_rng = np.random.default_rng(degradation_seed)
            degraded = apply_degradation(
                frames,
                boxes,
                scores,
                kind,
                severity,
                severity_rng,
                donor_boxes=donor_boxes,
            )
            inputs[anchor_index, severity] = calculate_q_features(
                degraded.frames,
                degraded.boxes,
                degraded.scores,
                degraded.ages,
                density,
                cfg.frame_width,
                cfg.frame_height,
            )
            interpolated[anchor_index, severity] = (
                degraded.is_synthetic_interpolated
            )
            gap_length[anchor_index, severity] = degraded.synthetic_gap_length
            anchor_distance[anchor_index, severity] = (
                degraded.distance_to_real_anchor
            )
        degradation[anchor_index] = kind
        videos[anchor_index] = video
        track_ids[anchor_index] = track_id
        start_frames[anchor_index] = int(frames[0])
        masks[anchor_index] = branch_mask(kind)

    return {
        "inputs": inputs,
        "severity": np.tile(
            np.arange(variants, dtype=np.int64), (count, 1)
        ),
        "branch_mask": masks,
        "degradation_type": degradation,
        "video_name": videos,
        "track_id": track_ids,
        "start_frame": start_frames,
        "is_synthetic_interpolated": interpolated,
        "synthetic_gap_length": gap_length,
        "distance_to_real_anchor": anchor_distance,
        "feature_names": np.asarray(Q_FEATURE_NAMES),
        "severity_names": np.asarray(SEVERITY_NAMES),
    }


def generate(cfg: QualityAuditConfig) -> dict:
    tracks = load_normal_training_tracks(cfg.train_tracks_txt)
    train_videos, val_videos = split_videos(
        tracks["video_name"].unique(), seed=42
    )
    train_anchors = collect_anchors(
        tracks,
        train_videos,
        cfg.q_sequence_length,
        cfg.q_stride,
        cfg.q_train_max_anchors,
        seed=42,
    )
    val_anchors = collect_anchors(
        tracks,
        val_videos,
        cfg.q_sequence_length,
        cfg.q_stride,
        cfg.q_val_max_anchors,
        seed=43,
    )
    cfg.synthetic_dir.mkdir(parents=True, exist_ok=True)
    train_data = build_split(tracks, train_anchors, cfg, seed=44)
    val_data = build_split(tracks, val_anchors, cfg, seed=45)
    train_path = cfg.synthetic_dir / "q_train.npz"
    val_path = cfg.synthetic_dir / "q_val.npz"
    np.savez_compressed(train_path, **train_data)
    np.savez_compressed(val_path, **val_data)
    summary = {
        "train_videos": len(train_videos),
        "val_videos": len(val_videos),
        "train_anchors": len(train_anchors),
        "val_anchors": len(val_anchors),
        "variants_per_anchor": len(SEVERITY_NAMES),
        "sequence_length": cfg.q_sequence_length,
        "input_dimension": len(Q_FEATURE_NAMES),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    (cfg.synthetic_dir / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    generate(QualityAuditConfig())
