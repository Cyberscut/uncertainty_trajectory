"""Strict MSE-vs-Gaussian future prediction experiment for ReconPred."""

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
from scipy.stats import spearmanr
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from config import Config
from dataset_probabilistic_recon_pred import prepare_future_datasets
from model_probabilistic_recon_pred import (
    DeterministicFutureReconPred,
    GaussianFutureReconPred,
    gaussian_future_evidence,
)
from trajectory_features import FEATURE_NAMES


MODES = ("future_mse_control", "future_gaussian")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def paths_for(args) -> dict[str, Path]:
    root = Path(args.checkpoint_dir)
    tag = f"L{args.seq_len}_H{args.pred_len}_{args.mode}"
    return {
        "checkpoint": root / f"recon_pred_{tag}.pth",
        "scaler": root / f"scaler_{tag}.pkl",
        "split": root / f"split_{tag}.json",
        "history": root / f"history_{tag}.json",
        "diagnostics": root / f"diagnostics_{tag}.json",
    }


def model_kwargs(cfg: Config, args) -> dict:
    return {
        "input_dim": cfg.INPUT_DIM,
        "d_model": cfg.D_MODEL,
        "nhead": cfg.NHEAD,
        "num_layers": cfg.NUM_ENCODER_LAYERS,
        "dim_feedforward": cfg.DIM_FEEDFORWARD,
        "dropout": cfg.DROPOUT,
        "pred_len": args.pred_len,
    }


def build_model(cfg: Config, args):
    kwargs = model_kwargs(cfg, args)
    if args.mode == "future_mse_control":
        return DeterministicFutureReconPred(**kwargs)
    return GaussianFutureReconPred(**kwargs)


def forward_losses(model, past, future, args):
    if args.mode == "future_mse_control":
        reconstruction, prediction = model(past)
        pred_loss = (prediction - future).pow(2).mean()
        variance = None
    else:
        reconstruction, mean, logvar = model(past)
        evidence = gaussian_future_evidence(
            future,
            mean,
            logvar,
            args.logvar_min,
            args.logvar_max,
        )
        pred_loss = evidence["nll"].mean()
        variance = evidence["variance"].mean()
    recon_loss = (reconstruction - past).pow(2).mean()
    total = args.recon_weight * recon_loss + args.pred_weight * pred_loss
    return total, recon_loss, pred_loss, variance


def run_epoch(model, loader, device, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(4, dtype=np.float64)
    count = 0
    for past, future in loader:
        past, future = past.to(device), future.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        total, recon, pred, variance = forward_losses(
            model, past, future, args
        )
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite future-prediction loss.")
        if training:
            total.backward()
            clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        batch_size = len(past)
        totals[0] += float(total.item()) * batch_size
        totals[1] += float(recon.item()) * batch_size
        totals[2] += float(pred.item()) * batch_size
        if variance is not None:
            totals[3] += float(variance.item()) * batch_size
        count += batch_size
    values = totals / max(count, 1)
    return {
        "total": float(values[0]),
        "recon": float(values[1]),
        "pred": float(values[2]),
        "variance": (
            float(values[3]) if args.mode == "future_gaussian" else None
        ),
    }


def save_checkpoint(path, model, args, epoch, val):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "val_loss": val["total"],
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "input_dim": 8,
            "recon_weight": args.recon_weight,
            "pred_weight": args.pred_weight,
            "smooth_window": args.smooth_window,
            "logvar_min": args.logvar_min,
            "logvar_max": args.logvar_max,
        },
        path,
    )


def collect_diagnostics(model, loader, device, args) -> dict:
    arrays = {
        key: []
        for key in (
            "logvar",
            "variance",
            "residual_sq",
            "standardized",
            "nll",
        )
    }
    model.eval()
    with torch.no_grad():
        for past, future in loader:
            past, future = past.to(device), future.to(device)
            _, mean, logvar = model(past)
            evidence = gaussian_future_evidence(
                future,
                mean,
                logvar,
                args.logvar_min,
                args.logvar_max,
            )
            arrays["logvar"].append(evidence["logvar"].cpu().numpy())
            arrays["variance"].append(evidence["variance"].cpu().numpy())
            arrays["residual_sq"].append(
                evidence["mu_mse"].cpu().numpy()
            )
            arrays["standardized"].append(
                evidence["standardized"].cpu().numpy()
            )
            arrays["nll"].append(evidence["nll"].cpu().numpy())
    arrays = {
        key: np.concatenate(parts, axis=0) for key, parts in arrays.items()
    }
    report = {"features": {}, "warnings": []}
    for dim, feature in enumerate(FEATURE_NAMES):
        logvar = arrays["logvar"][..., dim].ravel()
        variance = arrays["variance"][..., dim].ravel()
        residual = arrays["residual_sq"][..., dim].ravel()
        rho = spearmanr(variance, residual, nan_policy="omit").statistic
        lower = float(np.mean(logvar <= args.logvar_min + 1e-6))
        upper = float(np.mean(logvar >= args.logvar_max - 1e-6))
        item = {
            "logvar_mean": float(logvar.mean()),
            "logvar_std": float(logvar.std()),
            "logvar_min": float(logvar.min()),
            "logvar_max": float(logvar.max()),
            "clamp_lower_ratio": lower,
            "clamp_upper_ratio": upper,
            "variance_residual_sq_spearman": (
                float(rho) if np.isfinite(rho) else None
            ),
            "mu_mse_mean": float(residual.mean()),
            "standardized_mean": float(
                arrays["standardized"][..., dim].mean()
            ),
            "nll_mean": float(arrays["nll"][..., dim].mean()),
        }
        report["features"][feature] = item
        if lower > 0.05 or upper > 0.05:
            report["warnings"].append(
                f"{feature}: more than 5% of log-variance values hit a boundary."
            )
        if item["logvar_std"] < 1e-3:
            report["warnings"].append(
                f"{feature}: predicted log-variance is nearly constant."
            )
    report["global"] = {
        "finite": bool(
            all(np.isfinite(value).all() for value in arrays.values())
        ),
        "logvar_std": float(arrays["logvar"].std()),
        "variance_mean": float(arrays["variance"].mean()),
        "mu_mse_mean": float(arrays["residual_sq"].mean()),
        "standardized_mean": float(arrays["standardized"].mean()),
        "nll_mean": float(arrays["nll"].mean()),
    }
    return report


def train(args) -> None:
    os.chdir(Path(__file__).resolve().parent)
    set_seed(args.seed)
    cfg = Config()
    paths = paths_for(args)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"device={device}, mode={args.mode}, L={args.seq_len}, H={args.pred_len}")
    train_set, val_set, _, split = prepare_future_datasets(
        args.train_file,
        paths["scaler"],
        paths["split"],
        args.seq_len,
        args.pred_len,
        args.stride,
        args.smooth_window,
        args.val_ratio,
        args.seed,
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    print(
        f"tracks={split['train_track_count']}/{split['val_track_count']}, "
        f"windows={len(train_set)}/{len(val_set)}"
    )

    model = build_model(cfg, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    best_loss = math.inf
    stale = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(
            model, train_loader, device, args, optimizer
        )
        val_stats = run_epoch(model, val_loader, device, args)
        row = {
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats,
        }
        history.append(row)
        improved = val_stats["total"] < best_loss - args.min_delta
        print(
            f"[{epoch:02d}/{args.epochs}] "
            f"train={train_stats['total']:.6f} "
            f"val={val_stats['total']:.6f} "
            f"recon={val_stats['recon']:.6f} "
            f"pred={val_stats['pred']:.6f}",
            end="",
        )
        if improved:
            best_loss = val_stats["total"]
            stale = 0
            save_checkpoint(
                paths["checkpoint"], model, args, epoch, val_stats
            )
            print(" -> best")
        else:
            stale += 1
            print(f" stale={stale}/{args.patience}")
            if stale >= args.patience:
                print("early stopping")
                break

    paths["history"].write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    if args.mode == "future_gaussian":
        payload = torch.load(paths["checkpoint"], map_location=device)
        model.load_state_dict(payload["model_state"])
        diagnostics = collect_diagnostics(
            model, val_loader, device, args
        )
        paths["diagnostics"].write_text(
            json.dumps(diagnostics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for warning in diagnostics["warnings"]:
            print(f"WARNING: {warning}")
    print(f"finished={(time.time() - start) / 60:.1f} min")
    print(f"checkpoint={paths['checkpoint']}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Controlled deterministic/Gaussian future ReconPred training."
    )
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--train_file", default="data/train_data.txt")
    parser.add_argument(
        "--checkpoint_dir", default="checkpoints/probabilistic_future"
    )
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--recon_weight", type=float, default=0.4)
    parser.add_argument("--pred_weight", type=float, default=0.6)
    parser.add_argument("--logvar_min", type=float, default=-6.0)
    parser.add_argument("--logvar_max", type=float, default=4.0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
