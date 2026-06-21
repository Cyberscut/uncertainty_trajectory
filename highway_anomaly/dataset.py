import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import joblib
import os


class TrajectoryDataset(Dataset):
    def __init__(self, file_path, config, scaler=None, mode='train'):
        self.seq_len = config.SEQ_LEN
        self.stride = config.STRIDE
        self.data_sequences = []

        print(f"Loading data from {file_path}...")
        # 列索引: 0:Frame, 1:ID, 2:x, 3:y, 4:w, 5:h
        df = pd.read_csv(file_path, header=None)

        print("Processing features (Kinematics + Appearance)...")

        # 1. 预处理：按 ID 和 Frame 排序
        df = df.sort_values(by=[1, 0])

        ids = df[1].values
        x = df[2].values
        y = df[3].values
        w = df[4].values
        h = df[5].values

        # 防止除0
        h = np.where(h == 0, 1e-5, h)
        w = np.where(w == 0, 1e-5, w)

        # ID 变化掩码
        id_change_mask = (ids[1:] != ids[:-1])

        # --- A. 动力学特征 ---
        dx = np.diff(x, prepend=x[0])
        dy = np.diff(y, prepend=y[0])
        dx[1:][id_change_mask] = 0
        dy[1:][id_change_mask] = 0

        norm_dx = dx / h
        norm_dy = dy / h
        speed = np.sqrt(norm_dx ** 2 + norm_dy ** 2)

        accel = np.diff(speed, prepend=speed[0])
        accel[1:][id_change_mask] = 0

        angle = np.arctan2(dy, dx)
        feat_sin = np.sin(angle)
        feat_cos = np.cos(angle)

        # --- B. 外观/形状特征 (新增) ---
        # 1. 宽高比 (Aspect Ratio) - 解决拖车、骑车问题
        aspect_ratio = w / h

        # 2. 面积相对变化率 (Normalized Area Change) - 解决甩物、肢体剧动
        area = w * h
        area_diff = np.diff(area, prepend=area[0])
        area_diff[1:][id_change_mask] = 0

        # 归一化面积变化: dS / S (相对变化)
        # 加上极小值防止除以0
        norm_area_change = area_diff / (area + 1e-5)

        # 组合特征: [dx, dy, v, a, sin, cos, ar, da] -> 8维
        features = np.column_stack((
            norm_dx, norm_dy, speed, accel, feat_sin, feat_cos,
            aspect_ratio, norm_area_change
        ))

        # 2. 归一化 (StandardScaler)
        if mode == 'train':
            self.scaler = StandardScaler()
            normalized_features = self.scaler.fit_transform(features)
            if not os.path.exists(config.CHECKPOINT_DIR):
                os.makedirs(config.CHECKPOINT_DIR)
            joblib.dump(self.scaler, config.SCALER_PATH)
            print(f"Scaler saved to {config.SCALER_PATH}")
        else:
            if scaler is None:
                raise ValueError("Scaler must be provided in test mode")
            self.scaler = scaler
            normalized_features = self.scaler.transform(features)

        # 3. 序列切分
        unique_ids, indices = np.unique(ids, return_index=True)
        indices = np.append(indices, len(ids))

        count = 0
        for i in range(len(unique_ids)):
            start_idx = indices[i]
            end_idx = indices[i + 1]

            vehicle_len = end_idx - start_idx
            if vehicle_len < self.seq_len:
                continue

            vehicle_data = normalized_features[start_idx: end_idx]

            seqs = [vehicle_data[j: j + self.seq_len]
                    for j in range(0, vehicle_len - self.seq_len + 1, self.stride)]

            self.data_sequences.extend(seqs)
            count += 1

        self.data_sequences = np.array(self.data_sequences, dtype=np.float32)
        print(f"Generated {len(self.data_sequences)} sequences (Dim={config.INPUT_DIM}).")

    def __len__(self):
        return len(self.data_sequences)

    def __getitem__(self, idx):
        return torch.tensor(self.data_sequences[idx])