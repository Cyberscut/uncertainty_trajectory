from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import QualityAuditConfig
from .q_model import TrajectoryQualityNetwork


class SyntheticQualityDataset(Dataset):
    def __init__(
        self,
        path,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        data = np.load(path, allow_pickle=False)
        self.inputs = data["inputs"].astype(np.float32)
        self.severity = data["severity"].astype(np.int64)
        self.branch_mask = data["branch_mask"].astype(np.float32)
        if mean is None:
            mean = self.inputs.reshape(-1, self.inputs.shape[-1]).mean(axis=0)
        if std is None:
            std = self.inputs.reshape(-1, self.inputs.shape[-1]).std(axis=0)
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std, 1e-5).astype(np.float32)
        self.inputs = (self.inputs - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.inputs[index]),
            torch.from_numpy(self.severity[index]),
            torch.from_numpy(self.branch_mask[index]),
        )


def quality_loss(
    q: torch.Tensor,
    severity: torch.Tensor,
    branch_mask: torch.Tensor,
    margin: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    # q: [B, 4, T, 2], higher means more reliable.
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
        "rank": float(rank_loss.detach()),
        "ordinal": float(ordinal_loss.detach()),
        "smooth": float(smooth_loss.detach()),
    }


def forward_variants(
    model: nn.Module, inputs: torch.Tensor
) -> torch.Tensor:
    batch, variants, length, dim = inputs.shape
    output = model(inputs.reshape(batch * variants, length, dim))
    return torch.stack(
        (output["q_motion"], output["q_geometry"]), dim=-1
    ).reshape(batch, variants, length, 2)


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    losses, correct, total = [], 0.0, 0.0
    all_severity, all_quality = [], []
    for inputs, severity, branch_mask in loader:
        inputs, severity, branch_mask = (
            inputs.to(device),
            severity.to(device),
            branch_mask.to(device),
        )
        q = forward_variants(model, inputs)
        loss, _ = quality_loss(q, severity, branch_mask)
        losses.append(float(loss))
        mean_q = q.mean(dim=2)
        pair_correct = (mean_q[:, :-1] > mean_q[:, 1:]).float()
        pair_mask = branch_mask[:, None, :].expand_as(pair_correct)
        correct += float((pair_correct * pair_mask).sum())
        total += float(pair_mask.sum())
        for branch in range(2):
            valid = branch_mask[:, branch] > 0
            if valid.any():
                all_severity.extend(
                    severity[valid].reshape(-1).cpu().tolist()
                )
                all_quality.extend(
                    mean_q[valid, :, branch].reshape(-1).cpu().tolist()
                )
    correlation = float(
        spearmanr(all_severity, all_quality).statistic
    ) if all_quality else float("nan")
    return {
        "loss": float(np.mean(losses)),
        "ranking_accuracy": correct / max(total, 1.0),
        "severity_spearman": correlation,
    }


def train(
    cfg: QualityAuditConfig,
    epochs: int = 50,
    patience: int = 8,
    batch_size: int = 64,
) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    train_data = SyntheticQualityDataset(cfg.synthetic_dir / "q_train.npz")
    val_data = SyntheticQualityDataset(
        cfg.synthetic_dir / "q_val.npz",
        mean=train_data.mean,
        std=train_data.std,
    )
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrajectoryQualityNetwork(train_data.inputs.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    cfg.q_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = cfg.q_checkpoint_dir / "trajectory_quality_network.pth"
    scaler_path = cfg.q_checkpoint_dir / "q_feature_scaler.npz"
    np.savez(scaler_path, mean=train_data.mean, std=train_data.std)
    history, best, stale = [], float("inf"), 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for inputs, severity, branch_mask in train_loader:
            inputs, severity, branch_mask = (
                inputs.to(device),
                severity.to(device),
                branch_mask.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            q = forward_variants(model, inputs)
            loss, _ = quality_loss(q, severity, branch_mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))
        validation = evaluate(model, val_loader, device)
        scheduler.step(validation["loss"])
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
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
                    "epoch": epoch,
                    "validation": validation,
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= patience:
                break
    result = {
        "device": str(device),
        "best_val_loss": best,
        "epochs_ran": len(history),
        "checkpoint": str(checkpoint),
        "scaler": str(scaler_path),
        "best_validation": torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )["validation"],
        "history": history,
    }
    (cfg.q_checkpoint_dir / "training_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(
        json.dumps(
            train(
                QualityAuditConfig(),
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
