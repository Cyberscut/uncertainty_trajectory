from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader

from .config import QualityAuditConfig
from .q_features import Q_FEATURE_NAMES
from .q_variant_data import VariantQualityDataset
from .q_variant_models import build_q_model, parameter_count


def output_quality(output: dict, batch: int, variants: int, length: int):
    return torch.stack(
        (output["q_motion"], output["q_geometry"]), dim=-1
    ).reshape(batch, variants, length, 2)


def base_quality_loss(
    q: torch.Tensor,
    severity: torch.Tensor,
    branch_mask: torch.Tensor,
    margin: float = 0.08,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mask = branch_mask[:, None, None, :]
    adjacent = q[:, :-1] - q[:, 1:]
    rank = torch.relu(margin - adjacent) * mask
    rank_loss = rank.sum() / mask.expand_as(rank).sum().clamp_min(1.0)
    target = 1.0 - severity.float() / 3.0
    ordinal = (q - target[:, :, None, None]).pow(2) * mask
    ordinal_loss = ordinal.sum() / mask.expand_as(ordinal).sum().clamp_min(1.0)
    smooth_loss = (q[:, :, 1:] - q[:, :, :-1]).abs().mean()
    total = rank_loss + 0.3 * ordinal_loss + 0.05 * smooth_loss
    return total, {
        "rank": rank_loss,
        "ordinal": ordinal_loss,
        "smooth": smooth_loss,
    }


def multitask_loss(
    output: dict,
    type_index: torch.Tensor,
    severity: torch.Tensor,
    variants: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    aux = output["aux"]
    repeated_type = type_index[:, None].expand(-1, variants).reshape(-1)
    type_loss = nn.functional.cross_entropy(
        aux["type_logits"], repeated_type
    )
    severity_loss = nn.functional.cross_entropy(
        aux["severity_logits"], severity.reshape(-1)
    )
    return 0.2 * type_loss + 0.2 * severity_loss, {
        "type": type_loss,
        "severity": severity_loss,
    }


def equivalent_augmentation(
    standardized: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Apply quality-preserving transforms in the original feature space."""
    raw = standardized * std + mean
    augmented = raw.clone()
    # Horizontal flip.
    if torch.rand(()) < 0.5:
        augmented[..., 3] = 1.0 - augmented[..., 3]
    # Global translation, identical for every timestep and severity variant.
    shift = torch.empty(
        augmented.shape[0], 1, 1, 2, device=augmented.device
    ).uniform_(-0.05, 0.05)
    augmented[..., 3:5] += shift
    # Global isotropic scale; displacement and IoU quality stay unchanged.
    log_scale = torch.empty(
        augmented.shape[0], 1, 1, 1, device=augmented.device
    ).uniform_(-0.08, 0.08)
    scale = torch.exp(log_scale)
    augmented[..., 1:2] += 2.0 * log_scale
    augmented[..., 5:7] *= scale
    # A one-step temporal crop shift, with edge replication.
    if torch.rand(()) < 0.5:
        augmented = torch.cat((augmented[..., 1:, :], augmented[..., -1:, :]), dim=2)
    return (augmented - mean) / std


@torch.no_grad()
def update_ema(teacher: nn.Module, student: nn.Module, decay: float = 0.99):
    for teacher_parameter, student_parameter in zip(
        teacher.parameters(), student.parameters()
    ):
        teacher_parameter.mul_(decay).add_(
            student_parameter.detach(), alpha=1.0 - decay
        )


@torch.no_grad()
def evaluate_model(model, loader, device, version: str) -> dict[str, float]:
    model.eval()
    losses, correct, total = [], 0.0, 0.0
    severities, qualities = [], []
    type_correct = severity_correct = type_total = 0
    for inputs, severity, branch_mask, type_index in loader:
        inputs = inputs.to(device)
        severity = severity.to(device)
        branch_mask = branch_mask.to(device)
        type_index = type_index.to(device)
        batch, variants, length, dim = inputs.shape
        output = model(inputs.reshape(batch * variants, length, dim))
        q = output_quality(output, batch, variants, length)
        loss, _ = base_quality_loss(q, severity, branch_mask)
        if version == "v5":
            auxiliary, _ = multitask_loss(
                output, type_index, severity, variants
            )
            loss = loss + auxiliary
            type_prediction = output["aux"]["type_logits"].argmax(dim=1)
            severity_prediction = output["aux"]["severity_logits"].argmax(dim=1)
            type_target = (
                type_index[:, None].expand(-1, variants).reshape(-1)
            )
            type_correct += int((type_prediction == type_target).sum())
            severity_correct += int(
                (severity_prediction == severity.reshape(-1)).sum()
            )
            type_total += len(type_prediction)
        losses.append(float(loss))
        mean_q = q.mean(dim=2)
        pair_correct = (mean_q[:, :-1] > mean_q[:, 1:]).float()
        pair_mask = branch_mask[:, None, :].expand_as(pair_correct)
        correct += float((pair_correct * pair_mask).sum())
        total += float(pair_mask.sum())
        for branch in range(2):
            valid = branch_mask[:, branch] > 0
            if valid.any():
                severities.extend(severity[valid].reshape(-1).cpu().tolist())
                qualities.extend(
                    mean_q[valid, :, branch].reshape(-1).cpu().tolist()
                )
    result = {
        "loss": float(np.mean(losses)),
        "ranking_accuracy": correct / max(total, 1.0),
        "severity_spearman": float(
            spearmanr(severities, qualities).statistic
        ),
    }
    if version == "v5":
        result["type_accuracy"] = type_correct / max(type_total, 1)
        result["severity_accuracy"] = severity_correct / max(type_total, 1)
    return result


def benchmark_model(model, device, input_dim: int) -> dict[str, float]:
    model.eval()
    sample = torch.zeros(256, 20, input_dim, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    sequences = 256 * 100
    return {
        "parameter_count": parameter_count(model),
        "milliseconds_per_sequence": elapsed * 1000 / sequences,
        "sequences_per_second": sequences / elapsed,
    }


def variant_paths(
    cfg: QualityAuditConfig, version: str, seed: int
) -> tuple[Path, Path]:
    checkpoint_dir = cfg.root / "quality_uncertainty" / "checkpoints" / f"q_{version}" / f"seed_{seed}"
    output_dir = cfg.output_dir / "q_variants" / f"q_{version}" / f"seed_{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir, output_dir


def train_variant(
    cfg: QualityAuditConfig,
    version: str,
    seed: int,
    *,
    v6_backbone: str = "v1",
    epochs: int = 50,
    patience: int = 8,
    batch_size: int = 64,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_data = VariantQualityDataset(cfg.synthetic_dir / "q_train.npz")
    val_data = VariantQualityDataset(
        cfg.synthetic_dir / "q_val.npz",
        mean=train_data.mean,
        std=train_data.std,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_q_model(
        version, train_data.inputs.shape[-1], v6_backbone=v6_backbone
    ).to(device)
    teacher = None
    if version == "v6":
        teacher = copy.deepcopy(model).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    checkpoint_dir, output_dir = variant_paths(cfg, version, seed)
    checkpoint_path = checkpoint_dir / "model.pth"
    scaler_path = checkpoint_dir / "feature_scaler.npz"
    np.savez(scaler_path, mean=train_data.mean, std=train_data.std)
    mean = torch.tensor(train_data.mean, device=device)[None, None, None, :]
    std = torch.tensor(train_data.std, device=device)[None, None, None, :]
    best, stale, history = float("inf"), 0, []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for inputs, severity, branch_mask, type_index in train_loader:
            inputs = inputs.to(device)
            severity = severity.to(device)
            branch_mask = branch_mask.to(device)
            type_index = type_index.to(device)
            batch, variants, length, dim = inputs.shape
            optimizer.zero_grad(set_to_none=True)
            student_inputs = (
                equivalent_augmentation(inputs, mean, std)
                if version == "v6"
                else inputs
            )
            output = model(
                student_inputs.reshape(batch * variants, length, dim)
            )
            q = output_quality(output, batch, variants, length)
            loss, _ = base_quality_loss(q, severity, branch_mask)
            if version == "v5":
                auxiliary, _ = multitask_loss(
                    output, type_index, severity, variants
                )
                loss = loss + auxiliary
            if version == "v6":
                assert teacher is not None
                with torch.no_grad():
                    teacher_output = teacher(
                        inputs.reshape(batch * variants, length, dim)
                    )
                    teacher_q = output_quality(
                        teacher_output, batch, variants, length
                    )
                loss = loss + 0.1 * nn.functional.l1_loss(q, teacher_q)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if version == "v6":
                update_ema(teacher, model)
            epoch_losses.append(float(loss.detach()))
        validation = evaluate_model(model, val_loader, device, version)
        scheduler.step(validation["loss"])
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            **{f"val_{key}": value for key, value in validation.items()},
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(row))
        if validation["loss"] < best - 1e-5:
            best, stale = validation["loss"], 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_dim": train_data.inputs.shape[-1],
                    "version": version,
                    "seed": seed,
                    "v6_backbone": v6_backbone,
                    "epoch": epoch,
                    "validation": validation,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                break
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state"])
    benchmark = benchmark_model(model, device, len(Q_FEATURE_NAMES))
    summary = {
        "version": version,
        "seed": seed,
        "v6_backbone": v6_backbone if version == "v6" else None,
        "best_epoch": checkpoint["epoch"],
        "best_validation": checkpoint["validation"],
        "checkpoint": str(checkpoint_path),
        "scaler": str(scaler_path),
        "benchmark": benchmark,
        "epochs_ran": len(history),
        "history": history,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
