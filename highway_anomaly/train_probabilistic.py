"""Train deterministic and probabilistic trajectory AE baselines."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from config import Config
from dataset_probabilistic import prepare_train_val_datasets
from model import TrajectoryTransformerAE
from model_probabilistic import ProbabilisticTrajectoryAE, gaussian_nll_evidence
from trajectory_features import FEATURE_NAMES


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_paths(args) -> dict[str, Path]:
    tag = args.mode
    root = Path(args.checkpoint_dir)
    return {
        "checkpoint": root / f"trajectory_ae_{tag}.pth",
        "scaler": root / f"scaler_trajectory_ae_{tag}.pkl",
        "split": root / f"split_trajectory_ae_{tag}.json",
        "history": root / f"history_trajectory_ae_{tag}.json",
        "diagnostics": root / f"diagnostics_trajectory_ae_{tag}.json",
        "diagnostics_csv": root / f"diagnostics_trajectory_ae_{tag}.csv",
    }


def build_probabilistic_model(cfg: Config) -> ProbabilisticTrajectoryAE:
    return ProbabilisticTrajectoryAE(
        input_dim=cfg.INPUT_DIM,
        d_model=cfg.D_MODEL,
        nhead=cfg.NHEAD,
        num_layers=cfg.NUM_ENCODER_LAYERS,
        dim_feedforward=cfg.DIM_FEEDFORWARD,
        dropout=cfg.DROPOUT,
    )


def save_checkpoint(path: Path, model: nn.Module, args, epoch: int, val_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "val_loss": val_loss,
            "seq_len": args.seq_len,
            "input_dim": 8,
            "logvar_min": args.logvar_min,
            "logvar_max": args.logvar_max,
            "smooth_window": args.smooth_window,
        },
        path,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    optimizer: torch.optim.Optimizer | None,
    logvar_min: float,
    logvar_max: float,
    grad_clip: float,
) -> tuple[float, float | None]:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    variance_total = 0.0
    for batch in loader:
        batch = batch.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        if mode == "mse":
            prediction = model(batch)
            loss = torch.mean((prediction - batch) ** 2)
        else:
            mean, logvar = model(batch)
            evidence, clamped = gaussian_nll_evidence(
                batch, mean, logvar, logvar_min, logvar_max
            )
            loss = evidence.mean()
            variance_total += float(torch.exp(clamped).mean().item()) * len(batch)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {mode} loss encountered.")
        if training:
            loss.backward()
            clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += float(loss.item()) * len(batch)
        count += len(batch)
    mean_variance = variance_total / max(count, 1) if mode != "mse" else None
    return total / max(count, 1), mean_variance


def run_mse_warmup(
    model: ProbabilisticTrajectoryAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    grad_clip: float,
) -> list[dict]:
    model.freeze_logvar(True)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            mean, _ = model(batch)
            loss = torch.mean((mean - batch) ** 2)
            loss.backward()
            clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_total += float(loss.item()) * len(batch)
            train_count += len(batch)

        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                mean, _ = model(batch)
                loss = torch.mean((mean - batch) ** 2)
                val_total += float(loss.item()) * len(batch)
                val_count += len(batch)
        row = {
            "stage": "mse_warmup",
            "epoch": epoch,
            "train_loss": train_total / max(train_count, 1),
            "val_loss": val_total / max(val_count, 1),
        }
        history.append(row)
        print(
            f"[warmup {epoch:02d}/{epochs}] train_mse={row['train_loss']:.6f} "
            f"val_mse={row['val_loss']:.6f}"
        )
    model.freeze_logvar(False)
    return history


def collect_diagnostics(
    model: ProbabilisticTrajectoryAE,
    loader: DataLoader,
    device: torch.device,
    logvar_min: float,
    logvar_max: float,
) -> dict:
    model.eval()
    values = {name: [] for name in ("logvar", "variance", "residual_sq", "z_sq", "nll", "weighted", "penalty")}
    time_logvar = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            mean, raw_logvar = model(batch)
            evidence, logvar = gaussian_nll_evidence(batch, mean, raw_logvar, logvar_min, logvar_max)
            residual_sq = (batch - mean).pow(2)
            variance = torch.exp(logvar)
            z_sq = residual_sq / variance
            values["logvar"].append(logvar.cpu().numpy())
            values["variance"].append(variance.cpu().numpy())
            values["residual_sq"].append(residual_sq.cpu().numpy())
            values["z_sq"].append(z_sq.cpu().numpy())
            values["nll"].append(evidence.cpu().numpy())
            values["weighted"].append((0.5 * z_sq).cpu().numpy())
            values["penalty"].append((0.5 * logvar).cpu().numpy())
            time_logvar.append(logvar.cpu().numpy())

    arrays = {key: np.concatenate(parts, axis=0) for key, parts in values.items()}
    report = {"features": {}, "warnings": []}
    for dim, feature in enumerate(FEATURE_NAMES):
        logvar = arrays["logvar"][..., dim].ravel()
        variance = arrays["variance"][..., dim].ravel()
        residual_sq = arrays["residual_sq"][..., dim].ravel()
        z_sq = arrays["z_sq"][..., dim].ravel()
        nll = arrays["nll"][..., dim].ravel()
        correlation = spearmanr(variance, residual_sq, nan_policy="omit").statistic
        lower = float(np.mean(logvar <= logvar_min + 1e-6))
        upper = float(np.mean(logvar >= logvar_max - 1e-6))
        feature_report = {
            "logvar_mean": float(np.mean(logvar)),
            "logvar_std": float(np.std(logvar)),
            "logvar_min": float(np.min(logvar)),
            "logvar_max": float(np.max(logvar)),
            "clamp_lower_ratio": lower,
            "clamp_upper_ratio": upper,
            "variance_residual_sq_spearman": float(correlation) if np.isfinite(correlation) else None,
            "z_sq_mean": float(np.mean(z_sq)),
            "z_sq_p50": float(np.percentile(z_sq, 50)),
            "z_sq_p95": float(np.percentile(z_sq, 95)),
            "nll_mean": float(np.mean(nll)),
            "nll_p50": float(np.percentile(nll, 50)),
            "nll_p95": float(np.percentile(nll, 95)),
            "nll_p99": float(np.percentile(nll, 99)),
        }
        report["features"][feature] = feature_report
        if lower > 0.05 or upper > 0.05:
            report["warnings"].append(
                f"{feature}: more than 5% log-variance values reached a clamp boundary."
            )
        if feature_report["logvar_std"] < 1e-3:
            report["warnings"].append(f"{feature}: log-variance is nearly constant.")

    stacked_time = np.concatenate(time_logvar, axis=0)
    report["time_logvar_mean"] = np.mean(stacked_time, axis=(0, 2)).tolist()
    report["global"] = {
        "finite": bool(all(np.isfinite(array).all() for array in arrays.values())),
        "logvar_std": float(np.std(arrays["logvar"])),
        "variance_mean": float(np.mean(arrays["variance"])),
        "nll_mean": float(np.mean(arrays["nll"])),
        "weighted_residual_term_mean": float(np.mean(arrays["weighted"])),
        "logvar_penalty_term_mean": float(np.mean(arrays["penalty"])),
    }
    if not report["global"]["finite"]:
        report["warnings"].append("NaN or Inf detected in validation diagnostics.")
    if report["global"]["logvar_std"] < 1e-3:
        report["warnings"].append("All predicted log-variance values are nearly constant.")
    weighted = abs(report["global"]["weighted_residual_term_mean"])
    penalty = abs(report["global"]["logvar_penalty_term_mean"])
    if penalty > 5.0 * max(weighted, 1e-8):
        report["warnings"].append("NLL is dominated by the log-variance penalty term.")
    return report


def train(args) -> None:
    os.chdir(Path(__file__).resolve().parent)
    set_seed(args.seed)
    cfg = Config()
    paths = build_paths(args)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device={device}, mode={args.mode}")

    train_dataset, val_dataset, _, split = prepare_train_val_datasets(
        data_path=args.train_file,
        scaler_path=paths["scaler"],
        split_path=paths["split"],
        seq_len=args.seq_len,
        stride=args.stride,
        smooth_window=args.smooth_window,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(
        f"tracks train/val={split['train_track_count']}/{split['val_track_count']}, "
        f"windows={len(train_dataset)}/{len(val_dataset)}"
    )

    history = []
    if args.mode == "mse":
        model: nn.Module = TrajectoryTransformerAE(cfg).to(device)
    else:
        model = build_probabilistic_model(cfg).to(device)
        if args.mode == "gaussian_warmstart":
            model.load_legacy_ae(args.legacy_checkpoint, map_location=device)
            history.extend(
                run_mse_warmup(
                    model,
                    train_loader,
                    val_loader,
                    device,
                    args.warmup_epochs,
                    args.mse_learning_rate,
                    args.grad_clip,
                )
            )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.mse_learning_rate if args.mode == "mse" else args.nll_learning_rate)
    best_loss = math.inf
    stale = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_variance = run_epoch(
            model,
            train_loader,
            device,
            "mse" if args.mode == "mse" else "gaussian",
            optimizer,
            args.logvar_min,
            args.logvar_max,
            args.grad_clip,
        )
        val_loss, val_variance = run_epoch(
            model,
            val_loader,
            device,
            "mse" if args.mode == "mse" else "gaussian",
            None,
            args.logvar_min,
            args.logvar_max,
            args.grad_clip,
        )
        row = {
            "stage": args.mode,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_variance_mean": train_variance,
            "val_variance_mean": val_variance,
        }
        history.append(row)
        print(f"[{epoch:02d}/{args.epochs}] train={train_loss:.6f} val={val_loss:.6f}", end="")
        if val_loss < best_loss:
            best_loss = val_loss
            stale = 0
            save_checkpoint(paths["checkpoint"], model, args, epoch, val_loss)
            print(" -> best")
        else:
            stale += 1
            print(f" stale={stale}/{args.patience}")
            if stale >= args.patience:
                break

    paths["history"].write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.mode != "mse":
        payload = torch.load(paths["checkpoint"], map_location=device)
        model.load_state_dict(payload["model_state"])
        diagnostics = collect_diagnostics(
            model, val_loader, device, args.logvar_min, args.logvar_max
        )
        nll_history = [row for row in history if row["stage"] != "mse_warmup"]
        if len(nll_history) >= 5:
            recent = nll_history[-5:]
            first_variance = recent[0]["val_variance_mean"]
            last_variance = recent[-1]["val_variance_mean"]
            recent_losses = [row["val_loss"] for row in recent]
            if (
                first_variance is not None
                and last_variance is not None
                and last_variance > 1.2 * max(first_variance, 1e-8)
                and recent_losses[-1] >= min(recent_losses[:-1])
            ):
                diagnostics["warnings"].append(
                    "Validation variance increased by more than 20% over the last "
                    "five epochs without validation-NLL improvement."
                )
        paths["diagnostics"].write_text(
            json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        import pandas as pd

        pd.DataFrame.from_dict(diagnostics["features"], orient="index").rename_axis(
            "feature"
        ).reset_index().to_csv(paths["diagnostics_csv"], index=False)
        for warning in diagnostics["warnings"]:
            print(f"WARNING: {warning}")
    print(f"finished in {(time.time() - start) / 60:.1f} min")
    print(f"checkpoint={paths['checkpoint']}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train feature-level probabilistic trajectory AE.")
    parser.add_argument(
        "--mode",
        choices=("mse", "gaussian_scratch", "gaussian_warmstart"),
        default="gaussian_warmstart",
    )
    parser.add_argument("--train_file", default="data/train_data.txt")
    parser.add_argument("--checkpoint_dir", default="checkpoints/probabilistic")
    parser.add_argument("--legacy_checkpoint", default="checkpoints/transformer_ae.pth")
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--mse_learning_rate", type=float, default=1e-3)
    parser.add_argument("--nll_learning_rate", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--logvar_min", type=float, default=-6.0)
    parser.add_argument("--logvar_max", type=float, default=4.0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
