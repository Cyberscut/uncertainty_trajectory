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
    cfg.SEQ_LEN = args.seq_len
    cfg.PRED_LEN = args.pred_len
    cfg.RECON_WEIGHT = args.recon_weight
    cfg.PRED_WEIGHT = args.pred_weight
    tag = f"_{args.tag}" if args.tag else ""
    cfg.RECON_PRED_MODEL_PATH = os.path.join(
        cfg.CHECKPOINT_DIR,
        f"transformer_recon_pred_v2_L{args.seq_len}_H{args.pred_len}{tag}.pth",
    )
    cfg.RECON_PRED_SCALER_PATH = os.path.join(
        cfg.CHECKPOINT_DIR,
        f"scaler_recon_pred_v2_L{args.seq_len}_H{args.pred_len}{tag}.pkl",
    )
    cfg.EPOCHS = args.epochs
    cfg.CHECKPOINT_TAG = args.tag
    return cfg


def epoch_checkpoint_path(cfg, seq_len, pred_len, epoch_idx):
    tag = f"_{getattr(cfg, 'CHECKPOINT_TAG', '')}" if getattr(cfg, "CHECKPOINT_TAG", "") else ""
    return os.path.join(
        cfg.CHECKPOINT_DIR,
        f"transformer_recon_pred_v2_L{seq_len}_H{pred_len}{tag}_epoch{epoch_idx:03d}.pth",
    )


def train(args):
    os.chdir(Path(__file__).resolve().parent)
    cfg = patch_config(Config(), args)
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Training ReconPred V2 scale L={cfg.SEQ_LEN}, H={cfg.PRED_LEN}")

    dataset = TrajectoryReconPredDataset(cfg.TRAIN_FILE, cfg, mode="train")
    loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)

    model = TrajectoryReconPredTransformer(cfg).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    best_loss = float("inf")
    stale_epochs = 0
    start_time = time.time()
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_pred = 0.0
        for past, future in loader:
            past = past.to(device)
            future = future.to(device)

            optimizer.zero_grad()
            reconstruction, prediction = model(past)
            recon_loss = criterion(reconstruction, past)
            pred_loss = criterion(prediction, future)
            loss = cfg.RECON_WEIGHT * recon_loss + cfg.PRED_WEIGHT * pred_loss
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_recon += float(recon_loss.item())
            total_pred += float(pred_loss.item())

        denom = max(len(loader), 1)
        avg_loss = total_loss / denom
        avg_recon = total_recon / denom
        avg_pred = total_pred / denom
        print(
            f"Epoch [{epoch + 1}/{cfg.EPOCHS}] "
            f"loss={avg_loss:.6f}, recon={avg_recon:.6f}, pred={avg_pred:.6f}",
            end="",
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            stale_epochs = 0
            torch.save(model.state_dict(), cfg.RECON_PRED_MODEL_PATH)
            print("  --> [New Best] Model Saved")
        else:
            stale_epochs += 1
            print(f"  --> No Improvement ({stale_epochs}/{args.patience})")
            if stale_epochs >= args.patience:
                print("Early stopping.")
                break

        if args.save_every > 0 and ((epoch + 1) % args.save_every == 0):
            ckpt_path = epoch_checkpoint_path(cfg, cfg.SEQ_LEN, cfg.PRED_LEN, epoch + 1)
            torch.save(model.state_dict(), ckpt_path)
            print(f"      Saved checkpoint: {ckpt_path}")

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"Finished V2 scale L={cfg.SEQ_LEN}, H={cfg.PRED_LEN} in {elapsed / 60:.1f} min")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Model: {cfg.RECON_PRED_MODEL_PATH}")
    print(f"Scaler: {cfg.RECON_PRED_SCALER_PATH}")
    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(description="Train one scale for ReconPred V2 multi-scale backend.")
    parser.add_argument("--seq_len", type=int, required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--recon_weight", type=float, default=0.4)
    parser.add_argument("--pred_weight", type=float, default=0.6)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--tag", type=str, default="", help="Optional checkpoint filename suffix.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
