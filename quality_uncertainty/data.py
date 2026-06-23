from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED = {
    "frame_index",
    "track_id",
    "video_name",
    "cx",
    "cy",
    "w",
    "h",
    "score",
}


def load_tracks(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = sorted(REQUIRED - set(df.columns))
    if missing:
        raise ValueError(f"Missing track columns: {missing}")
    out = df.copy()
    out["frame_index"] = out["frame_index"].astype(int)
    out["track_id"] = out["track_id"].astype(str)
    out["video_name"] = out["video_name"].astype(str)
    out["is_synthetic_interpolated"] = False
    out["synthetic_gap_length"] = 0
    out["distance_to_real_anchor"] = 0
    out["analysis_track_id"] = out["track_id"]
    return out.sort_values(
        ["video_name", "track_id", "frame_index"]
    ).reset_index(drop=True)


def attach_gap_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["analysis_track_id", "frame_index"]).copy()
    grouped = out.groupby("analysis_track_id", sort=False)["frame_index"]
    out["frame_gap_before"] = grouped.diff().fillna(1).clip(lower=1).astype(int)
    out["frame_gap_after"] = (
        grouped.diff(-1).abs().fillna(1).clip(lower=1).astype(int)
    )
    out["track_age"] = out.groupby("analysis_track_id", sort=False).cumcount() + 1
    out["track_length"] = out.groupby("analysis_track_id", sort=False)[
        "frame_index"
    ].transform("size")
    return out


def split_at_gaps(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["track_id", "frame_index"]).copy()
    gap = out.groupby("track_id", sort=False)["frame_index"].diff().fillna(1) > 1
    segment = gap.groupby(out["track_id"]).cumsum().astype(int)
    out["analysis_track_id"] = (
        out["track_id"].astype(str) + "__seg" + segment.astype(str)
    )
    return attach_gap_metadata(out)


def interpolate_short_gaps(df: pd.DataFrame, max_gap: int = 10) -> pd.DataFrame:
    rows: list[dict] = []
    base_columns = list(df.columns)
    for _, track in df.groupby("track_id", sort=False):
        track = track.sort_values("frame_index")
        records = track.to_dict("records")
        for index, current in enumerate(records):
            rows.append(dict(current))
            if index == len(records) - 1:
                continue
            nxt = records[index + 1]
            delta = int(nxt["frame_index"] - current["frame_index"])
            missing = delta - 1
            if missing <= 0 or missing > max_gap:
                continue
            for offset in range(1, delta):
                ratio = offset / delta
                row = dict(current)
                row["frame_index"] = int(current["frame_index"] + offset)
                for column in ("cx", "cy", "w", "h", "score"):
                    row[column] = (
                        (1.0 - ratio) * float(current[column])
                        + ratio * float(nxt[column])
                    )
                row["is_synthetic_interpolated"] = True
                row["synthetic_gap_length"] = missing
                row["distance_to_real_anchor"] = min(offset, delta - offset)
                rows.append(row)
    out = pd.DataFrame(rows)
    for column in base_columns:
        if column not in out:
            out[column] = np.nan
    out["analysis_track_id"] = out["track_id"].astype(str)
    return attach_gap_metadata(out)


def prepare_strategy(
    df: pd.DataFrame, strategy: str, interpolation_max_gap: int = 10
) -> pd.DataFrame:
    if strategy in {"legacy", "gap_aware"}:
        out = df.copy()
        out["analysis_track_id"] = out["track_id"]
        return attach_gap_metadata(out)
    if strategy == "split_at_gap":
        return split_at_gaps(df)
    if strategy == "synthetic_interpolation":
        return interpolate_short_gaps(df, interpolation_max_gap)
    raise ValueError(f"Unknown gap strategy: {strategy}")

