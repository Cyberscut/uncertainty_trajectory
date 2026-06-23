from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import QualityAuditConfig
from .data import load_tracks
from .export_track_evidence import export_evidence


STRATEGIES = (
    "legacy",
    "gap_aware",
    "split_at_gap",
    "synthetic_interpolation",
)


def gap_neighborhoods(
    tracks: pd.DataFrame, frame_counts: dict[str, int], radius: int
) -> tuple[dict[str, np.ndarray], list[dict]]:
    masks = {
        video: np.zeros(count, dtype=bool) for video, count in frame_counts.items()
    }
    events = []
    for (video, track_id), track in tracks.groupby(
        ["video_name", "track_id"], sort=False
    ):
        frames = np.sort(track["frame_index"].to_numpy(dtype=int))
        for left, right in zip(frames[:-1], frames[1:]):
            gap = int(right - left)
            if gap <= 1:
                continue
            start = max(0, left - radius)
            end = min(frame_counts[str(video)], right + radius + 1)
            masks[str(video)][start:end] = True
            events.append(
                {
                    "video_name": str(video),
                    "track_id": str(track_id),
                    "left_frame": int(left),
                    "right_frame": int(right),
                    "gap": gap,
                    "gap_bin": (
                        "1-2"
                        if gap <= 2
                        else "3-5"
                        if gap <= 5
                        else "6-10"
                        if gap <= 10
                        else ">10"
                    ),
                }
            )
    return masks, events


def run_gap_experiment(cfg: QualityAuditConfig) -> dict:
    summaries = {
        strategy: export_evidence(
            cfg, strategy=strategy, write_track_csv=strategy == "legacy"
        )
        for strategy in STRATEGIES
    }
    frames = {
        strategy: pd.read_csv(summary["frame_csv"])
        for strategy, summary in summaries.items()
    }
    legacy = frames["legacy"]
    threshold = float(
        legacy.loc[legacy["gt"] == 0, "fused_score"].quantile(0.95)
    )
    frame_counts = legacy.groupby("video_name").size().astype(int).to_dict()
    tracks = load_tracks(cfg.tracks_csv)
    gap_masks, events = gap_neighborhoods(
        tracks, frame_counts, cfg.gap_neighborhood
    )
    event_df = pd.DataFrame(events)

    rows = []
    for strategy, df in frames.items():
        neighborhood = np.concatenate(
            [
                gap_masks[str(video)]
                for video in df["video_name"].drop_duplicates().tolist()
            ]
        )
        normal = df["gt"].to_numpy() == 0
        score = df["fused_score"].to_numpy()
        gt = df["gt"].to_numpy()
        non_gap = ~neighborhood
        row = {
            "strategy": strategy,
            "micro_auc": float(roc_auc_score(gt, score)),
            "micro_ap": float(average_precision_score(gt, score)),
            "normal_gap_fpr": float(
                np.mean(score[normal & neighborhood] >= threshold)
            ),
            "normal_non_gap_fpr": float(
                np.mean(score[normal & non_gap] >= threshold)
            ),
            "non_gap_auc": (
                float(roc_auc_score(gt[non_gap], score[non_gap]))
                if np.unique(gt[non_gap]).size == 2
                else float("nan")
            ),
            "non_gap_ap": (
                float(average_precision_score(gt[non_gap], score[non_gap]))
                if np.unique(gt[non_gap]).size == 2
                else float("nan")
            ),
        }
        rows.append(row)

    legacy_scores = legacy.set_index(["video_name", "frame_index"])[
        "fused_score"
    ]
    if len(event_df):
        event_df["boundary_score"] = event_df.apply(
            lambda row: max(
                float(legacy_scores.get((row.video_name, row.left_frame), 0.0)),
                float(legacy_scores.get((row.video_name, row.right_frame), 0.0)),
            ),
            axis=1,
        )
        gap_distribution = (
            event_df.groupby("gap_bin", observed=True)["boundary_score"]
            .agg(["count", "mean", "median", "max"])
            .reset_index()
            .to_dict("records")
        )
    else:
        gap_distribution = []

    result = {
        "normal_95pct_threshold_from_legacy": threshold,
        "strategies": rows,
        "gap_event_count": len(event_df),
        "gap_score_distribution": gap_distribution,
    }
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        cfg.output_dir / "gap_strategy_comparison.csv", index=False
    )
    event_df.to_csv(cfg.output_dir / "gap_events.csv", index=False)
    (cfg.output_dir / "gap_experiment_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run_gap_experiment(QualityAuditConfig())
