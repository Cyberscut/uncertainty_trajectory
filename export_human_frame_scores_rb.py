import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fusion_eval import compute_human_frame_scores, normalize_scores


def safe_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_tracks_from_csv(tracks_csv: str, video_name: str) -> pd.DataFrame:
    df = pd.read_csv(tracks_csv)
    if "video_name" in df.columns:
        video_df = df[df["video_name"] == video_name].copy()
    else:
        video_df = df[df["track_id"].astype(str).str.startswith(f"{video_name}_")].copy()

    required = {"frame_index", "track_id", "cx", "cy", "w", "h"}
    missing = sorted(required - set(video_df.columns))
    if missing:
        raise ValueError(f"Missing required track columns: {missing}")

    video_df["frame_index"] = video_df["frame_index"].apply(safe_int)
    return video_df


def load_tracks_from_txt(track_txt: str, video_name: str) -> pd.DataFrame:
    df = pd.read_csv(track_txt, header=None)
    if df.shape[1] < 6:
        raise ValueError(f"Track txt must have at least 6 columns [frame,id,x,y,w,h], got {df.shape[1]}")

    out_df = pd.DataFrame(
        {
            "frame_index": df.iloc[:, 0].apply(safe_int),
            "track_id": df.iloc[:, 1].apply(lambda x: f"{video_name}_{safe_int(x)}"),
            "video_name": video_name,
            "cx": df.iloc[:, 2].astype(float),
            "cy": df.iloc[:, 3].astype(float),
            "w": df.iloc[:, 4].astype(float),
            "h": df.iloc[:, 5].astype(float),
        }
    )
    return out_df


def derive_num_frames(track_df: pd.DataFrame, explicit_num_frames: int | None) -> int:
    if explicit_num_frames is not None and explicit_num_frames > 0:
        return explicit_num_frames
    if len(track_df) == 0:
        return 0
    return int(track_df["frame_index"].max()) + 1


def write_csv(path: str, rows):
    fieldnames = list(rows[0].keys()) if rows else ["video_name", "frame_index", "human_backend_score"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(args):
    project_root = Path(args.project_root)
    if args.track_txt:
        track_df = load_tracks_from_txt(args.track_txt, args.video_name)
    else:
        track_df = load_tracks_from_csv(args.tracks_csv, args.video_name)
    num_frames = derive_num_frames(track_df, args.num_frames)
    if num_frames <= 0:
        raise ValueError(f"No valid frames found for video {args.video_name}")

    raw_scores = compute_human_frame_scores(
        track_df,
        project_root,
        num_frames,
        sigma=args.sigma,
        lifecycle_align=args.human_lifecycle_align,
        lifecycle_track_quantile=args.human_lifecycle_track_quantile,
    )
    norm_scores = normalize_scores(raw_scores)

    rows = []
    for frame_index in range(num_frames):
        rows.append(
            {
                "video_name": args.video_name,
                "frame_index": frame_index,
                "human_backend_score": f"{float(norm_scores[frame_index]):.6f}",
                "human_backend_score_raw": f"{float(raw_scores[frame_index]):.6f}",
            }
        )

    os.makedirs(args.output_dir, exist_ok=True)
    output_csv = os.path.join(args.output_dir, args.output_csv)
    write_csv(output_csv, rows)

    nonzero_frames = int(np.count_nonzero(raw_scores > 0))
    topk_indices = np.argsort(norm_scores)[::-1][: min(args.topk, len(norm_scores))]
    summary = {
        "input": {
            "project_root": str(project_root),
            "tracks_csv": args.tracks_csv,
            "track_txt": args.track_txt or "",
            "video_name": args.video_name,
            "num_frames": num_frames,
            "sigma": args.sigma,
            "human_lifecycle_align": args.human_lifecycle_align,
            "human_lifecycle_track_quantile": args.human_lifecycle_track_quantile,
        },
        "stats": {
            "num_track_rows": int(len(track_df)),
            "num_nonzero_frames": nonzero_frames,
            "max_raw_score": float(np.max(raw_scores)) if len(raw_scores) else 0.0,
            "max_norm_score": float(np.max(norm_scores)) if len(norm_scores) else 0.0,
        },
        "top_frames": [
            {
                "frame_index": int(idx),
                "human_backend_score": float(norm_scores[idx]),
                "human_backend_score_raw": float(raw_scores[idx]),
            }
            for idx in topk_indices
        ],
        "outputs": {
            "human_score_csv": output_csv,
        },
    }

    summary_json = os.path.join(args.output_dir, "human_frame_score_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved human frame scores to {output_csv}")
    print(f"Saved score summary to {summary_json}")


def main():
    parser = argparse.ArgumentParser(
        description="Export frame-level human anomaly scores from highway_anomaly into a CSV consumable by residual_final_decision_rb.py."
    )
    parser.add_argument("--project_root", default="highway_anomaly", type=str)
    parser.add_argument("--tracks_csv", default="outputs/human_tracks_sorted.csv", type=str)
    parser.add_argument("--track_txt", default=None, type=str)
    parser.add_argument("--video_name", required=True, type=str)
    parser.add_argument("--output_dir", default="outputs/human_frame_scores_rb", type=str)
    parser.add_argument("--output_csv", default="human_frame_scores.csv", type=str)
    parser.add_argument("--num_frames", default=None, type=int)
    parser.add_argument("--sigma", default=10.0, type=float)
    parser.add_argument(
        "--human_lifecycle_align",
        action="store_true",
        help="Backfill each trajectory's strongest backend score to every frame where that trajectory appears.",
    )
    parser.add_argument(
        "--human_lifecycle_track_quantile",
        default=0.9,
        type=float,
        help="Only lifecycle-align tracks whose max backend score is above this per-video quantile. Use 0 to align all tracks.",
    )
    parser.add_argument("--topk", default=10, type=int)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
