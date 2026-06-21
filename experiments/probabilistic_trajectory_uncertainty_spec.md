# 第一阶段升级 Spec：特征级概率轨迹重建

## 研究目标

本阶段仅验证正常轨迹的特征级条件行为不确定性，不引入未来预测、多尺度、
motion/geometry 分组方差、bbox 质量不确定性或 reliability 校准。

输入为：

```text
X: [B, 20, 8]
```

模型输出为：

```text
mu:     [B, 20, 8]
logvar: [B, 20, 8]
```

新增实现独立于现有 AE 与 ReconPred 文件，旧模型和权重不会被覆盖。

## 数据协议

- 8维特征：`dx, dy, speed, acceleration, sin_theta, cos_theta,
  aspect_ratio, area_change`。
- 训练和评估统一使用 `trajectory_features.py`。
- bbox 使用相同的因果 rolling mean，默认窗口为5。
- 按完整 track 固定随机种子42划分：
  - 90%正常训练轨迹；
  - 10%正常验证轨迹。
- StandardScaler 仅在训练轨迹对应的帧上拟合。
- 窗口长度20，stride 5。

## 模型与损失

共享骨干：

```text
8D input -> Linear(8,64) -> positional encoding
         -> 3-layer Transformer Encoder
```

输出头：

```text
Mean Head       -> mu
LogVariance Head -> logvar
```

方差头最后一层以全零初始化，对应初始方差1。

逐维 Gaussian NLL：

\[
A_{t,d}=\frac12[
\exp(-s_{t,d})(x_{t,d}-\mu_{t,d})^2+s_{t,d}]
\]

其中 \(s=\operatorname{clamp}(\log\sigma^2,-6,4)\)。所有维度等权，
不沿用旧版手工特征权重。

## 三组最小实验

1. `mse`
   - 新数据划分上的等权 MSE AE baseline。
2. `gaussian_scratch`
   - 随机初始化并直接训练 Gaussian NLL。
3. `gaussian_warmstart`
   - 从原 `transformer_ae.pth` 映射 backbone 和 mean head；
   - 5 epoch MSE warm-up，冻结 logvar head；
   - 最多50 epoch NLL微调，patience=8。

统一配置：

```text
batch size: 64
MSE learning rate: 1e-3
NLL learning rate: 1e-4
gradient clipping: 1.0
```

## 评分协议

逐时刻轨迹分数：

\[
S_{i,t}=\frac18\sum_d A_{i,t,d}
\]

重叠窗口对同一track帧取平均；同一视频帧对所有track取最大值。

同时输出：

- raw frame score；
- Gaussian smoothing \(\sigma=10\) 的 legacy-compatible score；
- Micro/Macro AUROC；
- Micro/Macro AP；
- frame max track ID；
- 8维证据；
- top-3异常特征。

## 不确定性诊断

验证集逐维统计：

- logvar均值、标准差、范围；
- clamp上下界占比；
- variance与平方残差的Spearman相关性；
- 标准化残差 \(z^2\)；
- NLL的P50/P95/P99；
- 不同时间步的平均logvar。

当出现非有限值、超过5%的边界饱和、方差近似常数或NLL由logvar项主导时，
训练脚本给出警告。本阶段不自动加入方差正则、时序平滑或group结构。

## 运行命令

在 `highway_anomaly/` 下运行：

```powershell
python train_probabilistic.py --mode mse
python train_probabilistic.py --mode gaussian_scratch
python train_probabilistic.py --mode gaussian_warmstart
```

评估示例：

```powershell
python eval_probabilistic.py `
  --checkpoint checkpoints/probabilistic/trajectory_ae_gaussian_warmstart.pth `
  --scaler checkpoints/probabilistic/scaler_trajectory_ae_gaussian_warmstart.pkl
```

## 阶段判定

- warm-start训练稳定且方差不退化；
- 相比等权MSE，Micro AUROC或AP至少提升0.5个百分点；
- 另一核心指标下降不超过0.5个百分点；
- warm-start不弱于from-scratch；
- 逐维证据能形成有意义的异常归因。

通过后才进入group/hierarchical variance、概率ReconPred、多尺度和质量不确定性。

