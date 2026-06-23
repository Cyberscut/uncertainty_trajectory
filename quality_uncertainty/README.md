# 轨迹观测质量审计

本目录只新增质量审计与校准实验，不修改原 ReconPred 模型、checkpoint、
评估脚本或历史结果。

## Phase 1

在 `uncertainty_trajectory` 仓库根目录执行：

```powershell
python -m quality_uncertainty.export_track_evidence --strategy legacy
python -m quality_uncertainty.run_gap_experiment
python -m quality_uncertainty.run_quality_audit
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.generate_review_clips
```

逐轨迹导出的 Legacy frame max 必须复现历史后端的约 0.8285 Micro AUC。
生成结果位于 `quality_uncertainty/outputs/`，该目录被 Git 忽略。

人工查看 `outputs/review_clips/`，并填写
`outputs/review_manifest.csv` 的 `manual_label`。允许的标签已写在
`allowed_labels` 列。完成后执行：

```powershell
python -m quality_uncertainty.evaluate_manual_audit
```

如果只做无需人工的 bbox 规则审计，可运行：

```powershell
python -m quality_uncertainty.auto_label_review
```

该命令只根据 bbox/track 质量指标自动填表，不使用异常分数决定质量标签。
自动结果写入 `auto_quality_label`、`auto_quality_flags` 和
`auto_low_quality`，不会伪写 `manual_label`。至少两个独立质量指标同时
异常时才判为自动低质量。输出属于确定性代理标签，不能表述为人工标注
或质量真值。

只有以下条件同时满足，才允许进入 Phase 2：

1. 至少一个自动质量指标产生不低于 1.5 倍的高分误报富集；
2. 200 个片段全部完成标注；
3. 高分正常组的低质量比例比随机正常组高至少 20 个百分点。

当前代码不会绕过人工门槛自动训练 Q 网络。

## Phase 2

自动 bbox 审计通过后，生成正常训练轨迹的四级合成退化：

```powershell
python -m quality_uncertainty.generate_synthetic_q_data
```

训练双头 `q_motion/q_geometry` 网络：

```powershell
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.train_q --epochs 50 --patience 8
```

将学习到的 Q 接回 ReconPred，评估规则校准、lower-bound、条件分位校准
和固定等权安全融合：

```powershell
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.evaluate_q_calibration
```

在完整 `0.8500` SOTA 后处理系统上验证 Q：

```powershell
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.evaluate_q_on_sota
```

正式结果位于 `outputs/q_calibration_summary.json`。合成数据可重复生成，
因此 `synthetic_data/` 不进入 Git；当前最佳 Q checkpoint 保存在
`quality_uncertainty/checkpoints/`。
