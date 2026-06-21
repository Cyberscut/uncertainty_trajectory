import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config
from dataset_recon_pred import TrajectoryReconPredDataset
from model_recon_pred import TrajectoryReconPredTransformer


def patch_config(cfg, args):
    cfg.PRED_LEN = args.pred_len
    cfg.RECON_WEIGHT = args.recon_weight
    cfg.PRED_WEIGHT = args.pred_weight
    cfg.RECON_PRED_MODEL_PATH = os.path.join(cfg.CHECKPOINT_DIR, args.model_name)
    cfg.RECON_PRED_SCALER_PATH = os.path.join(cfg.CHECKPOINT_DIR, args.scaler_name)
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs
    return cfg


def train(args):
    os.chdir(Path(__file__).resolve().parent)
    cfg = patch_config(Config(), args)
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = TrajectoryReconPredDataset(cfg.TRAIN_FILE, cfg, mode="train")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    model = TrajectoryReconPredTransformer(cfg).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    best_loss = float("inf")
    counter = 0
    start_time = time.time()

    print(
        f"Start Recon+Pred training: L={cfg.SEQ_LEN}, H={cfg.PRED_LEN}, "
        f"weights=({cfg.RECON_WEIGHT}, {cfg.PRED_WEIGHT}), max_epochs={cfg.EPOCHS}"
    )

    for epoch in range(cfg.EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_pred = 0.0

        for past, future in train_loader:
            past = past.to(device)
            future = future.to(device)

            optimizer.zero_grad()
            reconstruction, prediction = model(past)
            recon_loss = criterion(reconstruction, past)
            pred_loss = criterion(prediction, future)
            loss = cfg.RECON_WEIGHT * recon_loss + cfg.PRED_WEIGHT * pred_loss
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_recon += float(recon_loss.item())
            epoch_pred += float(pred_loss.item())

        avg_loss = epoch_loss / max(len(train_loader), 1)
        avg_recon = epoch_recon / max(len(train_loader), 1)
        avg_pred = epoch_pred / max(len(train_loader), 1)
        print(
            f"Epoch [{epoch + 1}/{cfg.EPOCHS}], "
            f"loss={avg_loss:.6f}, recon={avg_recon:.6f}, pred={avg_pred:.6f}",
            end="",
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            counter = 0
            torch.save(model.state_dict(), cfg.RECON_PRED_MODEL_PATH)
            print("  --> [New Best] Model Saved")
        else:
            counter += 1
            print(f"  --> No Improvement ({counter}/{args.patience})")
            if counter >= args.patience:
                print(f"Early stopping after {args.patience} stale epochs.")
                break

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"Recon+Pred training finished in {elapsed / 60:.1f} min")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Model saved to: {cfg.RECON_PRED_MODEL_PATH}")
    print(f"Scaler saved to: {cfg.RECON_PRED_SCALER_PATH}")
    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(description="Train reconstruction + prediction trajectory backend.")
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--recon_weight", type=float, default=0.4)
    parser.add_argument("--pred_weight", type=float, default=0.6)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--model_name", type=str, default="transformer_recon_pred.pth")
    parser.add_argument("--scaler_name", type=str, default="scaler_recon_pred.pkl")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
