# 轨迹观测质量不确定性实验

本目录只新增Q质量审计、合成监督、条件分位校准和多版本实验，不修改原
ReconPred模型、checkpoint或历史评估结果。

## Phase 1：质量立意审计

```powershell
python -m quality_uncertainty.export_track_evidence --strategy legacy
python -m quality_uncertainty.run_gap_experiment
python -m quality_uncertainty.run_quality_audit
python -m quality_uncertainty.auto_label_review
```

Legacy导出必须复现历史后端约`0.8285` Micro AUC。自动标签属于确定性
bbox代理标签，不是人工标注或质量真值。

## Phase 2：Q-v1

```powershell
python -m quality_uncertainty.generate_synthetic_q_data
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.train_q --epochs 50 --patience 8
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.evaluate_q_calibration
D:\DevTools\Anaconda3\envs\sea-raft\python.exe -m quality_uncertainty.evaluate_q_on_sota
```

合成数据可重复生成，因此`synthetic_data/`不进入Git。冻结Q-v1的原始
代码、checkpoint和结果不被后续版本覆盖。

## Q-v1～Q-v6统一实验

单版本运行：

```powershell
python -m quality_uncertainty.run_q_variant --version v4 --seed 42
```

统一汇总：

```powershell
python -m quality_uncertainty.compare_q_variants
```

全部版本及候选三随机种子：

```powershell
python -m quality_uncertainty.run_all_q_variants
```

所有版本共用相同合成数据、正常验证集CDF、完整`0.8500` SOTA后端和固定
`0.5`安全融合。输出分别保存到：

```text
quality_uncertainty/checkpoints/q_vN/seed_N/
quality_uncertainty/outputs/q_variants/q_vN/seed_N/
```
