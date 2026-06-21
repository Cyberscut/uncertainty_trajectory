import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage
from sklearn.metrics import roc_auc_score


def run_command(cmd: list[str], cwd: Path, log_path: Path, force: bool) -> None:
    if log_path.exists() and not force:
        print(f"Skip existing log: {log_path}")
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(cmd))
    print("Log:", log_path)
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    log_text = "\n".join(
        [
            "=" * 80,
            "Command: " + " ".join(cmd),
            "=" * 80,
            proc.stdout,
            "[stderr]",
            proc.stderr,
        ]
    )
    log_path.write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}. See {log_path}")


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def detect_score_column(df: pd.DataFrame) -> str:
    preferred = [
        "human_recon_pred_v2c_score",
        "human_recon_pred_multiscale_v2_score",
        "human_recon_pred_score",
    ]
    for col in preferred:
        if col in df.columns:
            return col
    cols = [col for col in df.columns if col.endswith("_score") and col != "gt"]
    if not cols:
        raise ValueError("No score column found.")
    return cols[-1]


def compute_macro(df: pd.DataFrame, score_col: str) -> float:
    scene_aucs = []
    scene_ids = df["video_name"].astype(str).str.split("_").str[0]
    for _, group in df.groupby(scene_ids):
        if group["gt"].nunique() > 1:
            scene_aucs.append(roc_auc_score(group["gt"], group[score_col]))
    return float(np.mean(scene_aucs))


def evaluate_csv(csv_path: Path, method: str, note: str = "") -> dict:
    df = pd.read_csv(csv_path)
    score_col = detect_score_column(df)
    return evaluate_df(df, score_col, method, str(csv_path), note)


def evaluate_df(df: pd.DataFrame, score_col: str, method: str, output_csv: str, note: str = "") -> dict:
    return {
        "method": method,
        "micro_auc": float(roc_auc_score(df["gt"], df[score_col])),
        "macro_auc": compute_macro(df, score_col),
        "score_col": score_col,
        "output_csv": output_csv,
        "note": note,
    }


def build_track_stats(tracks_df: pd.DataFrame) -> pd.DataFrame:
    if "video_name" not in tracks_df.columns:
        tracks_df = tracks_df.copy()
        tracks_df["video_name"] = tracks_df["track_id"].astype(str).str.rsplit("_", n=1).str[0]

    tracks_df = tracks_df.sort_values(["video_name", "track_id", "frame_index"]).copy()
    tracks_df["track_age"] = tracks_df.groupby(["video_name", "track_id"]).cumcount() + 1
    return (
        tracks_df.groupby(["video_name", "frame_index"])["track_age"]
        .agg(active_tracks="count", mean_track_age="mean")
        .reset_index()
    )


def apply_joint_gate(df: pd.DataFrame, score_col: str, age_threshold: float, count_threshold: float) -> pd.DataFrame:
    out = df.copy()
    age_factor = np.clip(out["mean_track_age"].to_numpy(dtype=np.float32) / age_threshold, 0.0, 1.0)
    count_factor = np.clip(out["active_tracks"].to_numpy(dtype=np.float32) / count_threshold, 0.0, 1.0)
    out[score_col] = out[score_col].to_numpy(dtype=np.float32) * age_factor * count_factor
    return out


def apply_gaussian(df: pd.DataFrame, score_col: str, sigma: float) -> pd.DataFrame:
    out = []
    for _, group in df.groupby("video_name", sort=False):
        cur = group.copy()
        cur[score_col] = scipy.ndimage.gaussian_filter1d(cur[score_col].to_numpy(dtype=np.float32), sigma=sigma)
        out.append(cur)
    return pd.concat(out, ignore_index=True)


def apply_prefix(df: pd.DataFrame, score_col: str, prefix_len: int) -> pd.DataFrame:
    out = df.copy()
    out.loc[out["frame_index"] < prefix_len, score_col] = 0.0
    return out


def save_variant(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def generate_backend_outputs(args: argparse.Namespace, repo_root: Path) -> dict[str, Path]:
    py = sys.executable
    outputs = {
        "l20_e40": repo_root / "outputs/fusion_dataset_scores_optabl_l20e40_noalign.csv",
        "l32_e40": repo_root / "outputs/fusion_dataset_scores_optabl_l32e40_noalign.csv",
        "v2b_max": repo_root / "outputs/fusion_dataset_scores_optabl_v2b_l20e40_l32e40_noalign.csv",
        "v2c_weighted": repo_root / "outputs/fusion_dataset_scores_optabl_v2c_weighted_03_07_l20e40_l32e40_noalign.csv",
    }

    l20_model = "checkpoints/transformer_recon_pred_v2_L20_H5_epoch040.pth"
    l20_scaler = "checkpoints/scaler_recon_pred_v2_L20_H5.pkl"
    l32_model = f"checkpoints/transformer_recon_pred_v2_L32_H8_epoch{args.l32_epoch:03d}.pth"
    l32_scaler = "checkpoints/scaler_recon_pred_v2_L32_H8.pkl"

    run_specs = [
        (
            "l20_e40",
            [
                py,
                "fusion_eval_dataset_recon_pred_multiscale_v2.py",
                "--project_root",
                args.backend_root,
                "--tracks_csv",
                args.tracks_csv,
                "--mask_dir",
                args.mask_dir,
                "--scales",
                "20x5",
                "--model_path_map",
                f"20x5={l20_model}",
                "--scaler_path_map",
                f"20x5={l20_scaler}",
                "--macro",
                "--output_csv",
                str(outputs["l20_e40"].relative_to(repo_root)),
            ],
        ),
        (
            "l32_e40",
            [
                py,
                "fusion_eval_dataset_recon_pred_multiscale_v2.py",
                "--project_root",
                args.backend_root,
                "--tracks_csv",
                args.tracks_csv,
                "--mask_dir",
                args.mask_dir,
                "--scales",
                "32x8",
                "--model_path_map",
                f"32x8={l32_model}",
                "--scaler_path_map",
                f"32x8={l32_scaler}",
                "--macro",
                "--output_csv",
                str(outputs["l32_e40"].relative_to(repo_root)),
            ],
        ),
        (
            "v2b_max",
            [
                py,
                "fusion_eval_dataset_recon_pred_multiscale_v2.py",
                "--project_root",
                args.backend_root,
                "--tracks_csv",
                args.tracks_csv,
                "--mask_dir",
                args.mask_dir,
                "--scales",
                "20x5,32x8",
                "--model_path_map",
                f"20x5={l20_model},32x8={l32_model}",
                "--scaler_path_map",
                f"20x5={l20_scaler},32x8={l32_scaler}",
                "--macro",
                "--output_csv",
                str(outputs["v2b_max"].relative_to(repo_root)),
            ],
        ),
    ]

    for name, cmd in run_specs:
        if outputs[name].exists() and not args.force:
            print(f"Skip existing output: {outputs[name]}")
            continue
        run_command(cmd, repo_root, repo_root / f"outputs/research_logs/optabl_{name}.log", args.force)

    if not outputs["v2c_weighted"].exists() or args.force:
        run_command(
            [
                py,
                "fusion_eval_dataset_recon_pred_v2c_fusion_ablation.py",
                "--input_csv",
                str(outputs["v2b_max"].relative_to(repo_root)),
                "--fusion_mode",
                "weighted",
                "--l20_weight",
                "0.3",
                "--l32_weight",
                "0.7",
                "--macro",
                "--output_csv",
                str(outputs["v2c_weighted"].relative_to(repo_root)),
            ],
            repo_root,
            repo_root / "outputs/research_logs/optabl_v2c_weighted_03_07.log",
            args.force,
        )
    else:
        print(f"Skip existing output: {outputs['v2c_weighted']}")

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cumulative ReconPred optimization ablation.")
    parser.add_argument("--project_root", default=".", help="Repository root.")
    parser.add_argument("--backend_root", default="highway_anomaly")
    parser.add_argument("--tracks_csv", default="outputs/human_tracks.csv")
    parser.add_argument(
        "--mask_dir",
        default=r"D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    )
    parser.add_argument("--l32_epoch", type=int, default=40)
    parser.add_argument("--age_threshold", type=float, default=12.0)
    parser.add_argument("--count_threshold", type=float, default=4.0)
    parser.add_argument("--gaussian_sigma", type=float, default=5.0)
    parser.add_argument("--prefix_len", type=int, default=15)
    parser.add_argument("--summary_csv", default="outputs/recon_pred_optimization_ablation_summary.csv")
    parser.add_argument("--force", action="store_true", help="Regenerate intermediate CSVs even if they already exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.project_root).resolve()
    backend_root = repo_root / args.backend_root

    require_path(repo_root / args.tracks_csv, "tracks csv")
    require_path(Path(args.mask_dir), "mask dir")
    require_path(backend_root / "checkpoints/transformer_recon_pred_v2_L20_H5_epoch040.pth", "L20 epoch040 checkpoint")
    require_path(backend_root / "checkpoints/scaler_recon_pred_v2_L20_H5.pkl", "L20 scaler")
    require_path(backend_root / f"checkpoints/transformer_recon_pred_v2_L32_H8_epoch{args.l32_epoch:03d}.pth", "L32 checkpoint")
    require_path(backend_root / "checkpoints/scaler_recon_pred_v2_L32_H8.pkl", "L32 scaler")

    outputs = generate_backend_outputs(args, repo_root)

    rows = [
        evaluate_csv(
            outputs["l20_e40"],
            "1. L20/H5 checkpoint-selected",
            "L20 epoch40, reconstruction score",
        ),
        evaluate_csv(
            outputs["l32_e40"],
            "2. L32/H8 checkpoint-selected",
            f"L32 epoch{args.l32_epoch:03d}, reconstruction score",
        ),
        evaluate_csv(
            outputs["v2b_max"],
            "3. Multi-scale max(L20,L32)",
            "checkpoint-selected L20/L32, max fusion",
        ),
        evaluate_csv(
            outputs["v2c_weighted"],
            "4. V2c weighted 0.3 L20 + 0.7 L32",
            "checkpoint-selected weighted fusion",
        ),
    ]

    base_df = pd.read_csv(outputs["v2c_weighted"])
    score_col = detect_score_column(base_df)
    tracks_df = pd.read_csv(repo_root / args.tracks_csv)
    track_stats = build_track_stats(tracks_df)
    merged = base_df.merge(track_stats, on=["video_name", "frame_index"], how="left")
    merged["active_tracks"] = merged["active_tracks"].fillna(0).astype(np.float32)
    merged["mean_track_age"] = merged["mean_track_age"].fillna(0).astype(np.float32)

    joint_gate = apply_joint_gate(merged, score_col, args.age_threshold, args.count_threshold)
    joint_path = repo_root / "outputs/fusion_dataset_scores_optabl_v2c_joint_gate.csv"
    save_variant(joint_gate, joint_path)
    rows.append(
        evaluate_df(
            joint_gate,
            score_col,
            "5. V2c + joint gate",
            str(joint_path),
            f"age/count gate = {args.age_threshold:g}/{args.count_threshold:g}",
        )
    )

    smoothed = apply_gaussian(joint_gate, score_col, args.gaussian_sigma)
    smooth_path = repo_root / "outputs/fusion_dataset_scores_optabl_v2c_joint_gate_gaussian5.csv"
    save_variant(smoothed, smooth_path)
    rows.append(
        evaluate_df(
            smoothed,
            score_col,
            "6. V2c + joint gate + gaussian",
            str(smooth_path),
            f"sigma = {args.gaussian_sigma:g}",
        )
    )

    prefixed = apply_prefix(smoothed, score_col, args.prefix_len)
    prefix_path = repo_root / "outputs/fusion_dataset_scores_optabl_v2c_joint_gate_gaussian5_prefix15.csv"
    save_variant(prefixed, prefix_path)
    rows.append(
        evaluate_df(
            prefixed,
            score_col,
            "7. V2c + joint gate + gaussian + prefix",
            str(prefix_path),
            f"prefix_len = {args.prefix_len}",
        )
    )

    summary_path = repo_root / args.summary_csv
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nOptimization Ablation Summary")
    print("method,micro_auc,macro_auc,note")
    for row in rows:
        print(f"{row['method']},{row['micro_auc']:.4f},{row['macro_auc']:.4f},{row['note']}")
    print(f"\nSaved summary to: {summary_path}")


if __name__ == "__main__":
    main()
