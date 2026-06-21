# 组会汇报PPT文稿 - 轨迹异常检测后端升级实验总结

## 第1页 标题页

**基于轨迹建模的异常检测后端升级实验汇报**

- 项目：SEA-RAFT 高速场景异常检测后端
- 时间：2026-05-13
- 汇报人：[你的名字]

**讲稿提示**

这次汇报主要总结本阶段围绕后端异常检测所做的完整升级实验，包括主线升级、负结果验证、残差分支诊断，以及当前最优结果和下一步工作方向。

---

## 第2页 汇报框架

- 研究背景与本阶段目标
- 后端主线升级路径
- 有效升级实验与结果
- 无效或收益有限的升级方向
- 残差分支闭环诊断
- 当前最优结果与后续计划

**讲稿提示**

这次我不只是汇报“最好的结果是多少”，还会把每条升级线为什么做、做完之后得到什么结论，一起讲清楚。

---

## 第3页 研究背景与核心问题

**背景问题**

- 纯残差运动线索不稳定，容易受背景建模、阴影、边界大块噪声影响
- 单纯 AE 式轨迹重建能力有限，无法充分利用未来演化信息
- 需要找到一个更稳定、可持续提升 AUC 的后端主线

**本阶段核心目标**

- 构建更强的**轨迹异常检测后端**
- 从“能否继续靠残差分支提升”转向“先把轨迹主线做强”
- 验证不同 upgrade 思路是否真的对 AUC 有贡献

**讲稿提示**

这一阶段的核心不是堆更多模块，而是判断：到底哪条线能稳定提升异常检测能力。最终结果表明，轨迹建模是当前最有效的主线。

---

## 第4页 为什么先做生命周期对齐实验

**升级原因**

原始异常定义更接近“目标生命周期级别”的定义：

```text
只要异常目标在画面中出现，该帧就应该具有异常证据
```

所以第一步先检查：

- 轨迹分数是否应该沿目标生命周期传播
- 旧后端在更合理的异常定义下是否仍然可靠

**关键结果**

| 设置 | Micro AUC | Macro AUC |
|---|---:|---:|
| Old AE, no lifecycle alignment | 0.7540 | 0.7644 |
| Old AE, lifecycle alignment | 0.7138 | 0.7537 |
| ReconPred V1, no lifecycle alignment | 0.7993 | 0.8124 |
| ReconPred V1, lifecycle alignment | 0.7848 | 0.7889 |

**结论**

- 生命周期对齐本身没有直接把旧系统变强
- 反而暴露出旧 AE 后端不够可靠
- 这成为后续升级到 Recon + Pred 主线的重要动机

**讲稿提示**

这页不要讲成“alignment 失败了”，而要讲成“它帮助我们确认旧后端在更严格定义下不够强，因此必须升级模型本体”。

---

## 第5页 后端主线升级路径

**主线结构**

```text
过去轨迹窗口
-> 共享 Transformer 编码器
-> 重建头
-> 未来预测头
```

**主线升级维度**

- 从纯重建到 **重建 + 预测**
- 从单尺度到 **多时间尺度融合**
- 从固定最终 epoch 到 **checkpoint 选择**
- 从原始分数到 **推理时稳定化**

**讲稿提示**

这页是整场汇报的主干图，后面的实验都围绕这几个升级维度展开。

---

## 第6页 Upgrade 1：为什么做 Recon + Pred

**升级原因**

纯重建模型容易只学到“当前窗口能否被复制”，但异常目标往往还体现在：

- 未来运动趋势异常
- 尺度变化异常
- 运动状态转移异常

因此加入预测头，希望让模型同时学习：

```text
当前结构是否正常
+ 未来演化是否正常
```

**结果结论**

- Recon + Pred 明显强于旧 AE 线
- 它成为后续所有有效升级的基础后端

**讲稿提示**

这里强调“预测头不是装饰”，而是在轨迹异常检测里真正提供了额外时序判别能力。

---

## 第7页 Upgrade 2：为什么做多尺度融合

**升级原因**

单一时间窗口难以同时兼顾：

- 短时局部变化
- 长时运动趋势

因此引入多尺度：

```text
L20/H5：短上下文分支
L32/H8：长上下文分支
```

**关键实验结论**

- 最有效组合：`L20/H5 + L32/H8`
- `weighted fusion` 优于 `naive max fusion`
- 稳定最优权重：

```text
0.3 * L20 + 0.7 * L32
```

**主后端结果**

```text
Checkpoint-selected ReconPred V2c weighted fusion
without lifecycle alignment

L20 checkpoint = epoch 40
L32 checkpoint = epoch 40

Micro AUC = 0.8285
Macro AUC = 0.8445
```

**讲稿提示**

这页是主结果第一页，要让老师明确知道：当前最可靠的后端提升来自多尺度轨迹建模。

---

## 第8页 Upgrade 3：为什么做 Checkpoint Selection

**升级原因**

异常检测和普通监督任务不同：

- 训练 loss 继续下降
- 不代表 AUC 一定继续上升

怀疑模型后期可能“把异常也拟合掉”，所以做了：

```text
checkpoint-vs-AUC 曲线实验
```

**关键结果**

```text
L32/H8:
  best epoch = 40
  0.8256 / 0.8231

L20/H5:
  best macro epoch = 40
  best micro epoch = 50
```

**主线收益**

```text
原始 V2c noalign      = 0.8162 / 0.8347
checkpoint-selected后 = 0.8285 / 0.8445
```

**结论**

- 不是越训练越好
- checkpoint selection 本身就是有效 upgrade

**讲稿提示**

这是很重要的发现，因为它没有改架构，却带来了实打实的性能提升。

---

## 第9页 Upgrade 4：为什么做推理时稳定化

**升级原因**

观察到分数序列中存在：

- 局部尖峰
- 早期帧不稳定
- 邻近帧排序抖动

因此尝试在不改模型的情况下做推理后稳定化，包括：

- `joint_gate`
- `gaussian smoothing`
- `prefix suppression`

**最优组合**

```text
joint_gate + gaussian(5) + prefix15
```

**推荐全系统结果**

```text
L20@40 + L32@40
+ joint_gate + gaussian(5) + prefix15

Micro AUC = 0.8500
Macro AUC = 0.8583
```

**补充：micro 最优版本**

```text
L20@50 + L32@40
+ joint_gate + gaussian(5) + prefix15

Micro AUC = 0.8513
Macro AUC = 0.8460
```

**讲稿提示**

如果老师问“最后该报哪组结果”，建议主报 `0.8500 / 0.8583`，因为更均衡、更稳。

---

## 第10页 无效方向 1：Bottleneck 分支

**升级原因**

我们担心模型太容易复制输入，所以尝试加瓶颈，限制表示容量，逼模型学更有判别力的结构信息。

**结果**

```text
B16 = 0.8093 / 0.7542
B32 run-1 = 0.7714 / 0.7413
B32 run-2 = 0.7632 / 0.7641
```

**结论**

- 作为消融是有意义的
- 但当前固定容量瓶颈会损伤场景稳定性
- 不适合作为主线替代 V2c

---

## 第11页 无效方向 2：Masked Reconstruction

**升级原因**

希望避免模型“直接抄输入”，因此尝试：

- `timestep mask`
- `feature mask`
- `hybrid mask`
- `stability score`

理论上希望模型学到更强的结构恢复能力。

**实际结论**

- `feature mask` 比 `timestep mask` 稍好
- `hybrid` 没有超过 `feature`
- `stability score` 没有救回来
- 整条 Stage 5 masked 主线均明显低于当前 ReconPred 主线

**结论**

当前数据和后端下，masked reconstruction 不适合做主升级方向。

---

## 第12页 无效方向 3：标准化-反标准化与 RTE

**升级原因**

参考 RTdetector 思路，怀疑：

- 标准化空间里学习会削弱原始特征语义
- 输出后再反标准化，也许能恢复更有意义的误差空间

尝试了两版：

1. 全局 `inverse_transform` 打分
2. `window-level RTE` 窗口级标准化-反标准化

**结果**

```text
global raw-space scoring = 0.8022 / 0.7978
window-level RTE         = 0.6911 / 0.7161
```

**结论**

- 这个思路对一般时间序列有意义
- 但对当前 8D 轨迹特征后端明显不适合

---

## 第13页 无效方向 4：Context-Calibrated Score Calibration

**升级原因**

担心同样大小的异常分数在不同上下文中意义不同，因此尝试做：

- 全局校准
- scene 校准
- scene + speed_bin
- scene + speed_bin + area_change_bin

目标是让分数变成“相对于上下文的异常程度”。

**结果**

```text
raw                0.7929 / 0.8050
global             0.7929 / 0.8050
scene              0.7929 / 0.8050
scene_speed        0.7683 / 0.7665
scene_speed_area   0.7484 / 0.7672
```

**结论**

- 当前 bucket-based calibration 没有帮助
- 更细的 context 反而削弱了排序能力

**讲稿提示**

这里可以强调：不是所有“更聪明的校准”都会有用，当前特征里很多幅值本身就是异常信号，过度校准反而会把它抵消掉。

---

## 第14页 残差分支闭环诊断：为什么必须单独分析

**升级原因**

虽然主线已经转到轨迹后端，但残差分支仍然可能：

- 提供非人运动的补充线索
- 成为整体系统的重要辅助证据

所以需要先回答：

```text
残差分支到底是天然没用，
还是被前端 proposal 和过滤链路拖坏了？
```

**初始诊断**

```text
Human AUC:    0.7540 / 0.7644
Residual AUC: 0.4992 / 0.4998
Fused AUC:    0.7532 / 0.7634
```

**结论**

- residual-only 近似随机
- 直接融合还会拖后腿

---

## 第15页 残差分支为什么失效

### 1. Explanation 分支并不是没学会，而是学错了目标

```text
predicted_label accuracy vs pseudo_label = 0.9947
```

说明 explanation model 几乎完美复现了伪标签规则。

但当前伪标签学到的更像：

```text
能否被人框解释
```

而不是：

```text
是否对异常检测有帮助
```

### 2. 数据链路和 proposal 也有问题

```text
explanation_scores.csv 总行数 = 628196
可回填 video_name         = 269394
缺失 video_name           = 358802
```

还有不少 unexplained residual 仍然靠近人：

```text
near-human cover ratio = 0.3529
near-human IoU ratio   = 0.2941
```

**结论**

问题不是单个 MLP 太弱，而是：

```text
proposal noisy
+ task definition mismatch
+ pipeline incomplete
```

---

## 第16页 残差分支的有限可用性：Reliability Filtering

**升级原因**

既然 residual 直接融合不行，就尝试先做可靠性过滤，判断：

```text
清洗 proposal 后是否还有辅助价值
```

测试规则：

- overlap
- duration
- area
- overlap + duration
- strict

**最好结果**

```text
best_fused_macro = overlap_duration
fused = 0.7580 / 0.7695
```

说明：

- 残差分支不是完全没信号
- 真正问题更偏向 proposal 太脏

---

## 第17页 残差分支接入最强主线后的结论

**与当前最强轨迹系统融合**

```text
backend_best:
  human = 0.8266 / 0.8437
  fused = 0.8248 / 0.8465
```

```text
fullsystem_best:
  human = 0.8461 / 0.8534
  fused = 0.8445 / 0.8563
```

**结论**

- residual 过滤后对 `macro` 有一点补充倾向
- 但仍然会伤害 `micro`
- 仍然无法超过当前纯 trajectory 最强结果

**当前定位**

```text
残差分支 = 重要但待修复的独立闭环
不是当前最终主结果组成部分
```

---

## 第18页 本阶段最终结论

**最有效的升级主线**

```text
轨迹建模
+ 多尺度融合
+ checkpoint-aware selection
+ inference-time stabilization
```

**当前推荐主结果**

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15

Micro AUC = 0.8500
Macro AUC = 0.8583
```

**当前研究结论**

- trajectory backend 已经形成核心贡献
- 多条看似合理的 upgrade 已被系统验证为无效或收益有限
- residual branch 仍有研究价值，但需要单独修复闭环

---

## 第19页 下一步工作计划

### 轨迹主线

- 维持当前最强结果作为论文主结果
- 继续做更细粒度场景分析与稳健性分析

### 残差分支

重点修四件事：

1. front-end proposal quality
2. human-zone subtraction cleanup
3. residual reliability gating
4. explanation label/task redesign

**目标**

让 residual branch 从“噪声并行分支”变成“可靠辅助证据分支”。

---

## 附录页 A 关键结果总表

| 设置 | Micro AUC | Macro AUC |
|---|---:|---:|
| Old AE, no lifecycle alignment | 0.7540 | 0.7644 |
| Old AE, lifecycle alignment | 0.7138 | 0.7537 |
| ReconPred V1, no lifecycle alignment | 0.7993 | 0.8124 |
| ReconPred V1, lifecycle alignment | 0.7848 | 0.7889 |
| V2c weighted fusion, no lifecycle alignment | 0.8162 | 0.8347 |
| Main backend: checkpoint-selected V2c | 0.8285 | 0.8445 |
| Recommended full-system result | 0.8500 | 0.8583 |
| Micro-best supplemental result | 0.8513 | 0.8460 |
| Bottleneck B16 | 0.8093 | 0.7542 |
| Bottleneck B32 run-1 | 0.7714 | 0.7413 |
| Bottleneck B32 run-2 | 0.7632 | 0.7641 |
| Global raw-space scoring | 0.8022 | 0.7978 |
| Window-level RTE | 0.6911 | 0.7161 |
| Context calibration raw | 0.7929 | 0.8050 |
| Context calibration scene_speed | 0.7683 | 0.7665 |
| Context calibration scene_speed_area | 0.7484 | 0.7672 |
| Residual-only | 0.4992 | 0.4998 |
| Residual direct fusion | 0.7532 | 0.7634 |
| Residual filtered fusion, overlap_duration | 0.7580 | 0.7695 |

---

## 附录页 B 一句话总结

**建议汇报中的一句话总结**

本阶段最重要的结论是：轨迹异常检测的核心增益来自**多尺度轨迹建模、checkpoint 选择和推理时稳定化**，而不是 masked reconstruction、RTE 式标准化反标准化或直接残差融合；残差分支并非完全无效，但当前仍属于需要单独修复的重要闭环。
