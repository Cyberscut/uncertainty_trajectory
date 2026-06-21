# 轨迹异常检测项目：Transformer-Autoencoder (8D Features + Smoothing)

## 项目简介

本项目旨在使用 Transformer Autoencoder 模型，对高速交通视频中的行人轨迹进行异常检测。通过融合多维度动力学与外观特征，并引入先进的时序平滑技术，旨在提升模型对异常行为（如骑行、拖拽、剧烈动作）的检测性能，并实现高效的帧级异常评分。

## 主要改进与核心思想

本项目在之前的 Transformer Autoencoder 模型基础上，进行了以下关键改进：

### 1. **8维动力学与外观特征工程 (8D Feature Engineering)**
   *   **动力学特征**: 引入了**尺度归一化速度 (Normalized Velocity)**、**加速度 (Acceleration)**、**方向正余弦 (Sin/Cos Heading)**，以捕捉运动的精细变化。
   *   **外观特征**: 增加了**宽高比 (Aspect Ratio)** 和**归一化面积变化率 (Normalized Area Change)**，用于识别形态异常（如拖拽、肢体剧变）和区分不同物体。
   *   **输入维度**: 将模型的输入维度从原始的2维坐标扩展到 **8维**。

### 2. **轨迹平滑 (Trajectory Smoothing)**
   *   **输入端**: 对原始的 $(x, y)$ 轨迹坐标应用了**滑动平均（Moving Average）**。
      *   **目的**：减轻上游目标检测器（如 YOLO）导致的检测框抖动，优化速度和加速度特征的计算，提高模型对真实物理运动的敏感度。
   *   **输出端**: 对模型输出的每帧异常分数应用了**高斯平滑（Gaussian Smoothing）**。
      *   **目的**：过滤掉瞬时的检测噪声（False Positive Spikes），增强具有**时序连续性 (Temporal Continuity)** 的异常行为（如持续骑行、打斗）的显著性，从而提高 AUC 指标。

### 3. **对象级异常聚合 (Object-level Aggregation)**
   *   **核心逻辑**：“一票否决制”。
   *   **操作**：模型对检测到的每个对象的完整轨迹序列进行独立评估，计算其重建误差。在将分数映射回视频帧时，采用**最大值池化（Max Pooling）**策略。
   *   **目的**：确保只要画面中有一个对象的行为被判定为异常，该帧就获得相应的异常分数，并覆盖掉该帧内其他正常对象的低分。

### 4. **评估指标 (Evaluation Metrics)**
   *   **主要指标**：**Frame-level Micro-AUC**。
      *   **处理流程**：将所有视频帧的所有异常分数和真值标签合并，进行一次全局计算。
      *   **归一化**：采用**全局 Min-Max 归一化**，将所有原始预测分数映射到 [0, 1] 区间，以统一不同视频间可能存在的尺度差异。
   *   **可视化**：生成 ROC 曲线，直观展示模型性能。

## 文件结构

*   `config.py`: 存储所有项目配置和超参数。
*   `dataset.py`: 负责数据加载、预处理（特征提取、归一化）、滑动窗口切分。
*   `model.py`: 定义了 Transformer Autoencoder 模型结构。
*   `train.py`: 训练模型的脚本。
*   `eval.py`: **（此文件为本次重点）** 负责评估模型的性能，计算 AUC，并生成 ROC 曲线。
*   `utils.py`: 包含一些辅助函数（如 Positional Encoding）。
*   `requirements.txt`: 项目依赖库。

## 如何运行

1.  **环境配置**: 确保已安装 PyTorch, NumPy, Pandas, Scikit-learn, Matplotlib, SciPy。
2.  **数据准备**:
    *   将原始视频帧数据放在 `shanghaitech/testing/frames/` (或你指定的路径)。
    *   将提取好的轨迹 `.txt` 文件放在 `test/sorted_track/` 目录下。
    *   将对应的帧级真值 `.npy` 文件放在 `shanghaitech/testing/test_frame_mask/` 目录下。
3.  **模型训练**: 运行 `python train.py`
    *   **注意**: 训练前请删除 `checkpoints/` 文件夹，因为模型输入维度已从 2D 变为 8D。
4.  **模型评估**: 运行 `python eval.py`
    *   脚本会自动加载模型、Scaler，进行测试集评估，计算 AUC，并保存 ROC 曲线图。

## 预期结果

通过上述改进，我们期望在 ShanghaiTech 数据集上获得更高的 Frame-level AUC 指标（目标 80%+），并能更准确地识别轨迹的动力学和形态异常。

---