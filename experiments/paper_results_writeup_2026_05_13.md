# Paper Results Writeup - 2026-05-13

## Chinese

### 实验结果表述

我们首先比较了单尺度轨迹后端、多尺度融合后端以及后处理增强版本的性能。实验表明，去除 lifecycle alignment 后，双尺度加权融合结果优于此前的对齐版本。具体而言，基于 `L20/H5` 与 `L32/H8` 的 V2c 加权融合在 `noalign` 设置下取得了 `Micro AUC = 0.8162` 和 `Macro AUC = 0.8347`，优于先前对齐版本的 `0.8101 / 0.8157`。这一结果说明，对当前冻结 checkpoint 而言，直接保留原始帧级分数形状，再进行跨尺度融合，比额外的轨迹级传播更有效。

从消融结果看，短时尺度 `L20/H5` 更有利于保留中期轨迹细节，而长时尺度 `L32/H8` 更擅长捕获持续性的异常运动证据。简单的 `max` 融合会保留任一尺度的局部尖峰，因此稳定性不足；相比之下，加权融合能够更平衡地结合长时上下文与中时轨迹结构。权重扫描结果表明，`0.3 * L20/H5 + 0.7 * L32/H8` 在 `noalign` 设置下取得了最优的综合表现，因此被选为主方法结果。

在此基础上，我们进一步分析了推理阶段的分数稳定性问题。结果显示，当前模型在部分视频的前若干帧存在明显的异常高分偏置。基于这一现象，我们设计了轻量级后处理策略。实验表明，基于 active track count 的动态抑制，并结合短前缀 warm-up 抑制，可进一步将性能提升至 `Micro AUC = 0.8295` 和 `Macro AUC = 0.8414`。这一结果说明，除模型本身的多尺度融合外，适度的推理阶段稳定化也能带来额外收益。

### 结果表格推荐写法

```text
Method                                             Micro AUC   Macro AUC
L20/H5 recon-only, align                           0.7848      0.7889
L20/H5 recon-only, noalign                         0.7993      0.8124
L32/H8, align                                      0.8023      0.7827
L32/H8, noalign                                    0.8120      0.8240
V2b max(L20, L32), noalign                         0.8077      0.8267
V2c weighted (0.3 L20 + 0.7 L32), align           0.8101      0.8157
V2c weighted (0.3 L20 + 0.7 L32), noalign         0.8162      0.8347
V2c noalign + track-gate(4) + prefix10            0.8295      0.8414
```

### 推荐论文口径

主结果建议写为：

```text
V2c weighted fusion without lifecycle alignment
```

增强结果建议写为：

```text
Inference-time stabilization with track-count-aware warm-up suppression
```

不建议把 `prefix32 zero` 作为唯一 headline result，因为它虽然指标高，但更容易被理解为数据分布驱动的硬裁剪，而不是一般性方法贡献。

## English

### Results Narrative

We first compared single-scale trajectory backends, multi-scale fusion, and postprocessed enhanced variants. The results show that removing lifecycle alignment improves the dual-scale weighted fusion backend. Specifically, the V2c weighted fusion based on `L20/H5` and `L32/H8` achieves `Micro AUC = 0.8162` and `Macro AUC = 0.8347` under the `noalign` setting, outperforming the previous aligned version (`0.8101 / 0.8157`). This suggests that, for the current frozen checkpoints, preserving the raw frame-level score shape and then fusing complementary temporal scales is more effective than applying additional trajectory-level evidence propagation.

The ablation results further indicate that the short-scale branch `L20/H5` preserves medium-term trajectory details, while the long-scale branch `L32/H8` better captures persistent abnormal motion evidence. A naive `max` fusion is too aggressive because it keeps isolated peaks from either branch. In contrast, weighted fusion balances long-range context and anchor-scale structure more effectively. A weight sweep shows that `0.3 * L20/H5 + 0.7 * L32/H8` gives the strongest overall performance under the `noalign` setting, and is therefore selected as the main method result.

We also analyzed inference-time score instability. The results show a clear early-frame over-scoring bias in a subset of videos. Motivated by this observation, we tested lightweight postprocessing strategies. A dynamic suppression rule based on active track count, combined with a short warm-up prefix suppression, further improves the performance to `Micro AUC = 0.8295` and `Macro AUC = 0.8414`. This indicates that, beyond multi-scale fusion itself, moderate inference-time stabilization can yield additional gains.

### Suggested Table

```text
Method                                             Micro AUC   Macro AUC
L20/H5 recon-only, align                           0.7848      0.7889
L20/H5 recon-only, noalign                         0.7993      0.8124
L32/H8, align                                      0.8023      0.7827
L32/H8, noalign                                    0.8120      0.8240
V2b max(L20, L32), noalign                         0.8077      0.8267
V2c weighted (0.3 L20 + 0.7 L32), align           0.8101      0.8157
V2c weighted (0.3 L20 + 0.7 L32), noalign         0.8162      0.8347
V2c noalign + track-gate(4) + prefix10            0.8295      0.8414
```

### Recommended Framing

Use the following as the main method result:

```text
V2c weighted fusion without lifecycle alignment
```

Use the following as an enhanced system result:

```text
Inference-time stabilization with track-count-aware warm-up suppression
```

It is not recommended to use `prefix32 zero` as the sole headline result, because although it achieves strong numbers, it is easier to interpret as a dataset-specific hard cutoff rather than a general methodological contribution.
