# Paper Method Writeup - Postprocess Stabilization - 2026-05-13

## Chinese

### 方法段落

为缓解推理阶段早期帧分数不稳定的问题，我们在主后端分数之上引入了一个轻量级稳定化模块。该模块不改变轨迹编码器、重建预测分支或多尺度融合权重，只在最终帧级异常分数上施加一个与当前场景有效轨迹数量相关的抑制因子。直观上，当视频刚开始或场景中可用于支持异常判断的轨迹数量较少时，帧级异常分数更容易受到局部噪声或不完整轨迹的影响，因此需要适度降权。

具体地，设融合后的原始帧级异常分数为 `s_t`，第 `t` 帧的有效轨迹数量为 `n_t`，给定阈值 `tau`，我们定义轨迹数量门控因子为：

```text
g_t = min(n_t / tau, 1)
```

并将稳定化后的帧级分数写为：

```text
s'_t = g_t * s_t
```

在实验中，我们进一步结合一个很短的 warm-up 前缀抑制，即对前 `P` 帧直接置零：

```text
s''_t = 0,   if t < P
s''_t = s'_t, otherwise
```

这种设计的动机是：在视频开头阶段，轨迹长度尚短，轨迹统计特征不稳定，同时场景中的 active tracks 往往不足，容易导致不可靠的高分响应。相比直接使用较长的固定前缀裁剪，基于轨迹数量的门控更容易解释为一种与可观测证据充分性相关的推理阶段稳定化。

### 实验设定描述

在后处理消融中，我们固定主后端为：

```text
V2c noalign weighted fusion
score = 0.3 * L20/H5 + 0.7 * L32/H8
```

然后仅测试推理阶段稳定化策略。实验结果表明，当 `tau = 4` 且 `P = 10` 时，获得最佳综合表现：

```text
Micro AUC = 0.8295
Macro AUC = 0.8414
```

这说明，轻量级的证据充分性门控可以在不改变主模型结构的情况下，进一步提升排序质量。

### 论文中建议的定位

建议将这一模块写成：

```text
an inference-time stabilization strategy
```

而不是主模型的核心贡献。原因是：

```text
主贡献仍然是 reconstruction-prediction trajectory modeling
与 cross-scale weighted fusion；
后处理稳定化属于部署层增强。
```

## English

### Method Paragraph

To alleviate early-frame score instability during inference, we introduce a lightweight stabilization module on top of the main backend scores. This module does not modify the trajectory encoder, the reconstruction-prediction branches, or the multi-scale fusion weights. Instead, it applies a suppression factor to the final frame-level anomaly score based on the number of active trajectories in the current frame. Intuitively, when a video has just started or when only a few trajectories are available to support abnormality estimation, the frame-level score is more likely to be affected by local noise or incomplete track evidence, and should therefore be down-weighted.

Formally, let `s_t` denote the fused anomaly score at frame `t`, and let `n_t` be the number of active trajectories. Given a threshold `tau`, we define a track-count gating factor as:

```text
g_t = min(n_t / tau, 1)
```

The stabilized score is then computed as:

```text
s'_t = g_t * s_t
```

In practice, we further combine this with a short warm-up prefix suppression, which sets the first `P` frames to zero:

```text
s''_t = 0,   if t < P
s''_t = s'_t, otherwise
```

The motivation is that the beginning of a video often contains short and unstable trajectories, while the number of active trajectories is still limited. This makes the anomaly score more sensitive to unreliable peaks. Compared with using a long fixed temporal cutoff, the track-count-aware gating can be interpreted more naturally as an inference-time stabilization mechanism based on the sufficiency of observable evidence.

### Experimental Setting Paragraph

In the postprocessing ablation, we keep the main backend fixed as:

```text
V2c noalign weighted fusion
score = 0.3 * L20/H5 + 0.7 * L32/H8
```

We then evaluate only inference-time stabilization variants. The best configuration is obtained with `tau = 4` and `P = 10`, yielding:

```text
Micro AUC = 0.8295
Macro AUC = 0.8414
```

This suggests that a lightweight evidence-sufficiency gating rule can further improve ranking quality without changing the core model architecture.

### Recommended Paper Positioning

This module should be framed as:

```text
an inference-time stabilization strategy
```

rather than the central modeling contribution, because:

```text
the main contribution remains the reconstruction-prediction trajectory backend
and the cross-scale weighted fusion design,
while the stabilization module is better viewed as a deployment-oriented enhancement.
```
