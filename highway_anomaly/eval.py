import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy.ndimage

from config import Config
from model import TrajectoryTransformerAE

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ==========================================
# 特征计算 (必须与 dataset.py 保持一致)
# ==========================================
def smooth_trajectory_df(df, window_size=5):
    """前端去噪"""
    df[2] = df.groupby(1)[2].transform(lambda x: x.rolling(window=window_size, min_periods=1).mean())
    df[3] = df.groupby(1)[3].transform(lambda x: x.rolling(window=window_size, min_periods=1).mean())
    # 也可以平滑 w, h，防止宽高比跳变
    df[4] = df.groupby(1)[4].transform(lambda x: x.rolling(window=window_size, min_periods=1).mean())
    df[5] = df.groupby(1)[5].transform(lambda x: x.rolling(window=window_size, min_periods=1).mean())
    return df


def calculate_features_vectorized(df):
    ids = df[1].values
    x = df[2].values;
    y = df[3].values
    w = df[4].values;
    h = df[5].values

    h = np.where(h == 0, 1e-5, h)
    w = np.where(w == 0, 1e-5, w)
    id_change_mask = (ids[1:] != ids[:-1])

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    dx[1:][id_change_mask] = 0;
    dy[1:][id_change_mask] = 0

    norm_dx = dx / h;
    norm_dy = dy / h
    speed = np.sqrt(norm_dx ** 2 + norm_dy ** 2)

    accel = np.diff(speed, prepend=speed[0])
    accel[1:][id_change_mask] = 0

    angle = np.arctan2(dy, dx)
    feat_sin = np.sin(angle);
    feat_cos = np.cos(angle)

    # 新增特征
    aspect_ratio = w / h
    area = w * h
    area_diff = np.diff(area, prepend=area[0])
    area_diff[1:][id_change_mask] = 0
    norm_area_change = area_diff / (area + 1e-5)

    # 8维
    features = np.column_stack((
        norm_dx, norm_dy, speed, accel, feat_sin, feat_cos,
        aspect_ratio, norm_area_change
    ))
    return features


def evaluate():
    cfg = Config()
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')

    MASK_DIR = '../../datasets/shanghaitech/shanghaitech/testing/test_frame_mask'
    TRACK_DIR = '../../datasets/ped_track/test/my_track'

    if not os.path.exists(cfg.SCALER_PATH):
        print("请先重新运行 train.py 生成新的 scaler (因为输入变成8维了)")
        return

    print(f"Loading model (Dim={cfg.INPUT_DIM})...")
    scaler = joblib.load(cfg.SCALER_PATH)
    model = TrajectoryTransformerAE(cfg).to(device)
    model.load_state_dict(torch.load(cfg.MODEL_PATH, map_location=device))
    model.eval()

    # =======================================================
    # 特征加权 (8维)
    # [dx, dy, v, a, sin, cos, ar, da]
    # 重点放大: 速度(2), 加速度(3), 宽高比(6), 面积变化(7)
    # =======================================================
    feature_weights = torch.tensor([1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0]).to(device)

    npy_files = sorted([f for f in os.listdir(MASK_DIR) if f.endswith('.npy')])
    gt_list = []
    pred_list = []

    print(f"Starting evaluation with [Trajectory-level Smoothing]...")

    for npy_file in tqdm(npy_files):
        video_name = npy_file.split('.')[0]
        gt_path = os.path.join(MASK_DIR, npy_file)
        gt_mask = np.load(gt_path)
        num_frames = len(gt_mask)

        # 初始化当前视频的帧级分数
        video_frame_scores = np.zeros(num_frames)

        track_file_path = os.path.join(TRACK_DIR, f"{video_name}_sorted.txt")
        has_track = False
        if os.path.exists(track_file_path):
            try:
                df = pd.read_csv(track_file_path, header=None)
                if len(df) > 0: has_track = True
            except:
                pass

        if not has_track:
            gt_list.extend(gt_mask)
            pred_list.extend(video_frame_scores)
            continue

        # 预处理
        df = df.sort_values(by=[1, 0])
        df = smooth_trajectory_df(df, window_size=5)  # 输入去噪

        features = calculate_features_vectorized(df)
        norm_features = scaler.transform(features)

        frames = df[0].values.astype(int)
        ids = df[1].values

        # === 核心改动：按对象(Object)进行完整处理 ===
        # 我们不再零散处理，而是提取出一辆车的完整生命周期
        unique_ids, start_indices = np.unique(ids, return_index=True)
        end_indices = np.append(start_indices[1:], len(ids))

        for i in range(len(unique_ids)):
            s_idx, e_idx = start_indices[i], end_indices[i]
            if (e_idx - s_idx) < cfg.SEQ_LEN: continue

            # 获取该对象的所有数据
            obj_feats = norm_features[s_idx: e_idx]
            obj_frames = frames[s_idx: e_idx]

            # 制作 Batch
            input_list = []
            for j in range(0, len(obj_feats) - cfg.SEQ_LEN + 1, cfg.STRIDE):
                input_list.append(obj_feats[j: j + cfg.SEQ_LEN])

            if not input_list: continue

            input_tensor = torch.tensor(np.array(input_list), dtype=torch.float32).to(device)

            # 推理
            with torch.no_grad():
                recon = model(input_tensor)
                # 加权 MSE
                diff_sq = (recon - input_tensor) ** 2
                weighted_diff = diff_sq * feature_weights
                # (Batch, Seq)
                loss_per_frame = torch.mean(weighted_diff, dim=2).cpu().numpy()

            # === 对象级 Loss 聚合 ===
            # 我们先构建这个对象在它生命周期内的原始 Loss 曲线
            # 长度等于该对象出现的帧数
            obj_len = len(obj_frames)
            obj_loss_curve = np.zeros(obj_len)
            obj_count_curve = np.zeros(obj_len)  # 用于处理重叠窗口平均

            for b_idx in range(len(input_list)):
                seq_loss = loss_per_frame[b_idx]
                # 计算在对象生命周期中的相对索引
                start_rel = b_idx * cfg.STRIDE
                end_rel = start_rel + cfg.SEQ_LEN

                # 简单累加 (也可以取最大，这里用累加+平均更平滑)
                obj_loss_curve[start_rel: end_rel] += seq_loss
                obj_count_curve[start_rel: end_rel] += 1

            # 取平均得到该对象的原始 Loss 曲线
            obj_count_curve[obj_count_curve == 0] = 1
            obj_loss_curve = obj_loss_curve / obj_count_curve

            # === 关键步骤：对象级时序平滑 (Trajectory Smoothing) ===
            # 这一步体现了“利用异常轨迹出现的帧数入手”的思想
            # 如果这个对象是异常的，它的 Loss 曲线应该持续较高
            # 我们用一个较大的高斯核，把瞬间的抖动抹平，把持续的异常扩散开
            obj_loss_curve = scipy.ndimage.gaussian_filter1d(obj_loss_curve, sigma=10)

            # === 投影回全局视频帧 ===
            for k, frame_idx in enumerate(obj_frames):
                if frame_idx < num_frames:
                    # Max Pooling: 如果这个对象比当前帧记录的异常分更高，就更新
                    if obj_loss_curve[k] > video_frame_scores[frame_idx]:
                        video_frame_scores[frame_idx] = obj_loss_curve[k]

        # 存入总列表
        gt_list.extend(gt_mask)
        pred_list.extend(video_frame_scores)

    # 全局归一化 + AUC 计算
    gt_array = np.array(gt_list)
    pred_array = np.array(pred_list)
    pred_array = np.nan_to_num(pred_array)

    g_min = np.min(pred_array)
    g_max = np.max(pred_array)

    if g_max - g_min > 1e-6:
        pred_array = (pred_array - g_min) / (g_max - g_min)
    else:
        pred_array = np.zeros_like(pred_array)

    auc_score = roc_auc_score(gt_array, pred_array)
    print("\n" + "=" * 40)
    print(f"Final AUC: {auc_score:.4f}")
    print("=" * 40)


if __name__ == "__main__":
    evaluate()