import argparse
import csv
import math
from pathlib import Path


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_test_data(txt_path):
    rows = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 6:
                continue

            frame_index = int(parts[0])
            track_id = parts[1]
            bbox_x = safe_float(parts[2])
            bbox_y = safe_float(parts[3])
            w = safe_float(parts[4])
            h = safe_float(parts[5])
            score = safe_float(parts[6], 1.0) if len(parts) > 6 else 1.0
            cx = bbox_x + w / 2.0
            cy = bbox_y + h / 2.0

            rows.append({
                'frame_index': frame_index,
                'track_id': track_id,
                'video_name': track_id.rsplit('_', 1)[0] if '_' in track_id else '',
                'cx': cx,
                'cy': cy,
                'w': w,
                'h': h,
                'score': score,
            })
    return rows


def parse_sorted_track_dir(track_dir: Path):
    rows = []
    txt_files = sorted(track_dir.glob("*_sorted.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No *_sorted.txt files found in {track_dir}")

    for txt_path in txt_files:
        video_name = txt_path.stem.replace("_sorted", "")
        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 6:
                    continue

                frame_index = int(parts[0])
                local_track_id = parts[1]
                track_id = f"{video_name}_{local_track_id}"
                bbox_x = safe_float(parts[2])
                bbox_y = safe_float(parts[3])
                w = safe_float(parts[4])
                h = safe_float(parts[5])
                score = safe_float(parts[6], 1.0) if len(parts) > 6 else 1.0
                cx = bbox_x + w / 2.0
                cy = bbox_y + h / 2.0

                rows.append({
                    'frame_index': frame_index,
                    'track_id': track_id,
                    'video_name': video_name,
                    'cx': cx,
                    'cy': cy,
                    'w': w,
                    'h': h,
                    'score': score,
                })
    return rows


def attach_motion(rows):
    rows.sort(key=lambda x: (x['track_id'], x['frame_index']))
    prev_by_track = {}
    for row in rows:
        bbox_x = row['cx'] - row['w'] / 2.0
        bbox_y = row['cy'] - row['h'] / 2.0
        row['bbox_x'] = bbox_x
        row['bbox_y'] = bbox_y

        prev = prev_by_track.get(row['track_id'])
        if prev is None:
            vx = 0.0
            vy = 0.0
            speed = 0.0
            direction = 0.0
        else:
            dt = max(row['frame_index'] - prev['frame_index'], 1)
            vx = (row['cx'] - prev['cx']) / dt
            vy = (row['cy'] - prev['cy']) / dt
            speed = math.sqrt(vx * vx + vy * vy)
            direction = math.degrees(math.atan2(vy, vx)) if speed > 0 else prev['direction']

        row['vx'] = vx
        row['vy'] = vy
        row['speed'] = speed
        row['direction'] = direction
        prev_by_track[row['track_id']] = row

    rows.sort(key=lambda x: (x['frame_index'], x['track_id']))
    return rows


def write_csv(rows, output_path):
    fieldnames = [
        'frame_index',
        'track_id',
        'video_name',
        'cx',
        'cy',
        'w',
        'h',
        'bbox_x',
        'bbox_y',
        'vx',
        'vy',
        'speed',
        'direction',
        'score',
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input_dir',
        default=r'd:\scut_project\datasets\ped_track\test\sorted_track',
        type=str,
        help='Directory containing per-video *_sorted.txt track files',
    )
    parser.add_argument(
        '--input_txt',
        default='',
        type=str,
        help='Optional path to a single combined trajectory txt',
    )
    parser.add_argument(
        '--output_csv',
        default='outputs/human_tracks.csv',
        type=str,
        help='Path to converted human track csv',
    )
    args = parser.parse_args()

    if args.input_txt:
        rows = parse_test_data(args.input_txt)
    else:
        rows = parse_sorted_track_dir(Path(args.input_dir))
    if not rows:
        source = args.input_txt if args.input_txt else args.input_dir
        raise ValueError(f"No valid rows were parsed from {source}")

    rows = attach_motion(rows)
    output_path = Path(args.output_csv)
    write_csv(rows, output_path)
    print(f"Saved converted track csv to {output_path}")
    print(f"Total rows: {len(rows)}")


if __name__ == '__main__':
    main()
