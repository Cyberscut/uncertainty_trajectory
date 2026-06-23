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
