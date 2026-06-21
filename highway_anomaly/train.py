import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time  # 用于计时

from config import Config
from dataset import TrajectoryDataset
from model import TrajectoryTransformerAE


def train():
    cfg = Config()
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 准备数据
    # 注意：train_dataset 初始化时会 Fit Scaler 并保存
    print("Preparing dataset...")
    train_dataset = TrajectoryDataset(cfg.TRAIN_FILE, cfg, mode='train')
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)

    # 2. 初始化模型
    model = TrajectoryTransformerAE(cfg).to(device)

    # 3. 优化器配置
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    # ==========================================
    # 核心改进：早停与最佳模型保存机制
    # ==========================================
    best_loss = float('inf')  # 初始化为无穷大
    patience = 5  # 容忍度：如果连续5轮Loss没降，就停
    counter = 0  # 计数器
    # ==========================================

    # 4. 训练循环
    if not os.path.exists(cfg.CHECKPOINT_DIR):
        os.makedirs(cfg.CHECKPOINT_DIR)

    model.train()
    start_time = time.time()  # 开始计时
    print(f"Start training for max {cfg.EPOCHS} epochs...")

    for epoch in range(cfg.EPOCHS):
        epoch_loss = 0
        for batch_idx, inputs in enumerate(train_loader):
            inputs = inputs.to(device)  # (Batch, Seq, 8)

            optimizer.zero_grad()

            # 前向传播
            reconstructions = model(inputs)

            # 计算损失
            loss = criterion(reconstructions, inputs)

            # 反向传播
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # 计算平均 Loss
        avg_loss = epoch_loss / len(train_loader)

        # 打印进度
        print(f"Epoch [{epoch + 1}/{cfg.EPOCHS}], Loss: {avg_loss:.6f}", end="")

        # ==========================================
        # 核心逻辑：判断是否保存模型
        # ==========================================
        if avg_loss < best_loss:
            best_loss = avg_loss
            counter = 0  # 重置计数器
            # 【只在 Loss 创新低时保存模型】
            torch.save(model.state_dict(), cfg.MODEL_PATH)
            print("  --> [New Best] Model Saved!")
        else:
            counter += 1
            print(f"  --> No Improvement ({counter}/{patience})")

            # 早停判断
            if counter >= patience:
                print(f"\n[Early Stopping] Loss hasn't improved for {patience} epochs. Stopping.")
                break
        # ==========================================

    # 5. 结束统计
    end_time = time.time()
    total_time = end_time - start_time
    m, s = divmod(total_time, 60)
    h, m = divmod(m, 60)

    print("=" * 40)
    print(f"Training Finished!(强制过拟合版)")
    print(f"Total Time: {int(h)}h {int(m)}m {int(s)}s")
    print(f"Best Loss: {best_loss:.6f}")
    print(f"Best Model saved to: {cfg.MODEL_PATH}")
    print("=" * 40)


if __name__ == "__main__":
    train()