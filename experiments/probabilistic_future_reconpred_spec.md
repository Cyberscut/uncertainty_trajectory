# 概率未来预测 ReconPred：严格对照实验

## 目的

该实验只回答一个问题：

> 在完全相同的轨迹输入、Transformer骨干和未来预测目标下，将确定性MSE未来预测
> 改为特征级Gaussian NLL，是否能提高异常检测能力？

所有实现均为新增文件，不修改原有ReconPred模型、训练脚本、评测脚本和权重。

## 严格对照

### Future MSE Control

\[
X_{1:T}\rightarrow\hat X_{T+1:T+H}
\]

\[
L_{\mathrm{pred}}=
\operatorname{MSE}(\hat X_{T+1:T+H},X_{T+1:T+H})
\]

### Future Gaussian

\[
X_{1:T}\rightarrow
\mu_{T+1:T+H},\log\sigma^2_{T+1:T+H}
\]

\[
L_{\mathrm{pred}}=
\frac12\left[
\exp(-s)(X-\mu)^2+s
\right]
\]

未来目标天然不可见，因此不存在完整输入自重建中的恒等映射问题。

两组实验共享：

- 8维轨迹特征；
- 序列长度与预测长度；
- Transformer encoder；
- reconstruction head；
- prediction mean head；
- 90%/10%正常轨迹划分；
- StandardScaler；
- Adam、学习率、batch size和early stopping；
- reconstruction loss及其权重。

Gaussian模型只额外增加prediction log-variance head。

## 默认配置

```text
L=20
H=5
stride=5
batch size=64
learning rate=1e-4
maximum epochs=50
patience=8
min_delta=1e-4
reconstruction weight=0.4
future prediction weight=0.6
logvar clamp=[-6,4]
```

Gaussian模型从随机初始化直接使用NLL训练，不执行MSE warm-up。

## 评分拆解

Gaussian模型同时评估：

\[
E_\mu=(X-\mu)^2
\]

\[
E_z=\frac{(X-\mu)^2}{\sigma^2}
\]

\[
E_\sigma=\log\sigma^2
\]

\[
E_{\mathrm{NLL}}=\frac12(E_z+E_\sigma)
\]

判断方式：

1. `future_gaussian/pred_mu_mse` 对比 `future_mse_control/pred_mu_mse`：
   判断Gaussian训练是否损害未来均值预测。
2. `pred_standardized` 对比 `pred_mu_mse`：
   判断方差归一化是否改善异常排序。
3. `pred_nll` 对比 `pred_mu_mse`：
   判断完整Gaussian likelihood是否有增益。
4. `pred_logvar`：
   观察模型不确定性本身是否携带异常信号。

此外报告先对重建分支和预测分支进行视频内归一化，再按固定权重融合的补充指标：

```text
fused_branch_norm_mu
fused_branch_norm_standardized
fused_branch_norm_nll
```

这些融合结果用于观察对完整ReconPred的影响；核心统计结论仍以prediction-only严格
对照为准。

## 运行

```powershell
python scripts/run_probabilistic_future_reconpred.py
```

输出位于：

```text
outputs/probabilistic_future/
checkpoints/probabilistic_future/
```

主比较文件：

```text
outputs/probabilistic_future/L20_H5_comparison.csv
outputs/probabilistic_future/L20_H5_decision.json
```

## 停止条件

如果满足以下条件，应停止行为Gaussian路线：

- Gaussian的`pred_mu_mse`不弱于MSE control，但`standardized`与`NLL`均无提升；
- 方差仍大规模达到clamp边界；
- 方差与正常验证集平方残差缺乏稳定相关性；
- L20/H5与L32/H8两个尺度结论一致。

如果只有某个尺度有效，则将尺度作为条件因素继续验证，而不是直接推广为通用结论。
