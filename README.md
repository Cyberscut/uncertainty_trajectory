# Uncertainty Trajectory VAD

这是从原 SEA-RAFT 仓库中抽取出的轨迹异常检测项目。当前保留内容聚焦于：

- 8 维 bbox 轨迹特征；
- Transformer AE / reconstruction-prediction baseline；
- L20/H5 与 L32/H8 多尺度轨迹建模；
- 当前最佳 checkpoint 与 frame-level 结果；
- 后续特征级概率重建与观测质量不确定性研究。

## 当前数据

- `highway_anomaly/data/train_data.txt`
- `highway_anomaly/data/test_data.txt`
- `outputs/human_tracks.csv`
- `outputs/train_human_tracks.csv`
- `outputs/test_human_tracks.csv`

## 当前关键权重

- `transformer_ae.pth`：原始 MSE AE baseline
- `transformer_recon_pred.pth`：基础 reconstruction-prediction 模型
- `transformer_recon_pred_v2_L20_H5_epoch040.pth`
- `transformer_recon_pred_v2_L20_H5_epoch050.pth`
- `transformer_recon_pred_v2_L32_H8_epoch040.pth`

对应 scaler 均保存在 `highway_anomaly/checkpoints/`。

## 当前关键结果

- 主后端：L20@40 + L32@40，0.3/0.7 加权，无 lifecycle alignment
  - Micro AUC: 0.8285
  - Macro AUC: 0.8445
- 推荐完整系统：joint gate + Gaussian(5) + prefix15
  - Micro AUC: 0.8500
  - Macro AUC: 0.8583
- Micro-best 补充结果
  - Micro AUC: 0.8513
  - Macro AUC: 0.8460

详细记录见 `experiments/final_experiment_summary_2026_05_13.md`。

## 主要入口

- `highway_anomaly/train.py`：MSE AE baseline
- `highway_anomaly/train_recon_pred.py`：基础重建 + 预测
- `highway_anomaly/train_recon_pred_scale_v2.py`：多尺度训练
- `highway_anomaly/train_probabilistic.py`：第一阶段 MSE / Gaussian AE 三模型训练
- `highway_anomaly/eval_probabilistic.py`：逐时刻、逐特征概率证据评估
- `fusion_eval_dataset_recon_pred.py`：单模型数据集评估
- `scripts/eval_best_checkpoint_fusion.py`：关键 checkpoint 多尺度融合
- `scripts/eval_combined_refinement.py`：后处理增强评估
- `scripts/run_probabilistic_phase1.py`：第一阶段三模型训练、评估与判定汇总

## 后续研究

1. 将重建头升级为逐时刻、逐特征的 `mu` 与 `log variance` 输出。
2. 使用 Gaussian NLL 建模正常轨迹的条件行为不确定性。
3. 验证 bbox / tracking 质量是否导致正常样本误报。
4. 研究模型无关、可插拔的观测可靠性校准模块。
