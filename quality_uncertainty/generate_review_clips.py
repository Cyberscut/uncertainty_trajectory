from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import QualityAuditConfig


LABELS = (
    "good",
    "jitter",
    "occlusion",
    "small_box",
    "boundary_truncation",
    "drift",
    "id_switch",
    "fragmentation",
    "interpolation_like",
    "uncertain",
)


def _deduplicate(
    candidates: pd.DataFrame,
    count: int,
    seed: int | None = None,
    min_distance: int = 20,
) -> pd.DataFrame:
    selected = []
    ordered = (
        candidates.sample(frac=1.0, random_state=seed)
        if seed is not None
        else candidates
    )
    for row in ordered.itertuples():
        if any(
            item.video_name == row.video_name
            and abs(item.frame_index - row.frame_index) < min_distance
            for item in selected
        ):
            continue
        selected.append(row)
        if len(selected) >= count:
            break
    return pd.DataFrame(selected)


def select_review_samples(frames: pd.DataFrame) -> pd.DataFrame:
    normal = frames[frames["gt"] == 0].copy()
    abnormal = frames[frames["gt"] == 1].copy()
    high_fp = normal.nlargest(min(len(normal), 2000), "fused_score")
    high_abnormal = abnormal.nlargest(min(len(abnormal), 1000), "fused_score")
    samples = [
        _deduplicate(high_fp, 100).assign(sample_group="high_score_normal"),
        _deduplicate(normal, 50, 43).assign(sample_group="random_normal"),
        _deduplicate(high_abnormal, 50).assign(
            sample_group="high_score_abnormal"
        ),
    ]
    out = pd.concat(samples, ignore_index=True)
    return out.drop_duplicates(["video_name", "frame_index"]).head(200)


def render_clip(
    row,
    all_tracks: pd.DataFrame,
    cfg: QualityAuditConfig,
    output_path: Path,
    radius: int = 20,
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Rendering review clips requires opencv-python. "
            "Use --manifest-only or run in the sea-raft environment."
        ) from exc

    image_paths = sorted((cfg.frames_dir / row.video_name).glob("*"))
    if not image_paths:
        return
    first = cv2.imread(str(image_paths[0]))
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    start, end = max(0, row.frame_index - radius), min(
        len(image_paths), row.frame_index + radius + 1
    )
    video_tracks = all_tracks[all_tracks["video_name"] == row.video_name]
    for frame_index in range(start, end):
        image = cv2.imread(str(image_paths[frame_index]))
        current = video_tracks[video_tracks["frame_index"] == frame_index]
        for track in current.itertuples():
            x1 = int(track.cx - track.w / 2)
            y1 = int(track.cy - track.h / 2)
            x2 = int(track.cx + track.w / 2)
            y2 = int(track.cy + track.h / 2)
            winner = str(track.track_id) == str(row.review_track_id)
            color = (0, 0, 255) if winner else (160, 160, 160)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            if winner:
                cv2.putText(
                    image,
                    f"{track.track_id} conf={track.score:.2f}",
                    (max(0, x1), max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        cv2.putText(
            image,
            (
                f"frame={frame_index} center={row.frame_index} "
                f"score={row.fused_score:.3f} group={row.sample_group}"
            ),
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(image)
    writer.release()


def generate_review(cfg: QualityAuditConfig, render: bool = True) -> Path:
    frame_path = cfg.output_dir / "frame_evidence_legacy.csv"
    track_path = cfg.output_dir / "quality_metrics_track_evidence.csv"
    frames = pd.read_csv(frame_path)
    tracks = pd.read_csv(track_path)
    winner = (
        tracks[tracks["is_frame_max_track"]]
        .sort_values("fused_score")
        .drop_duplicates(["video_name", "frame_index"], keep="last")
    )
    samples = select_review_samples(frames)
    samples = samples.merge(
        winner[
            [
                "video_name",
                "frame_index",
                "track_id",
                "score",
                "frame_gap_before",
                "frame_gap_after",
            ]
        ].rename(
            columns={
                "track_id": "review_track_id",
                "score": "detector_confidence",
            }
        ),
        on=["video_name", "frame_index"],
        how="left",
    )
    samples["manual_label"] = ""
    samples["manual_notes"] = ""
    samples["allowed_labels"] = "|".join(LABELS)
    clip_dir = cfg.output_dir / "review_clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    samples["clip_path"] = [
        str(
            clip_dir
            / f"{index:03d}_{row.video_name}_f{int(row.frame_index):04d}.mp4"
        )
        for index, row in samples.iterrows()
    ]
    manifest = cfg.output_dir / "review_manifest.csv"
    samples.to_csv(manifest, index=False)
    if render:
        raw_tracks = pd.read_csv(cfg.tracks_csv)
        for row in samples.itertuples():
            render_clip(row, raw_tracks, cfg, Path(row.clip_path))
    print(f"review_manifest={manifest}")
    print(f"sample_count={len(samples)}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    generate_review(QualityAuditConfig(), render=not args.manifest_only)
