# ReconPred V3: Bottleneck L32/H8/B32

## Purpose

This version tests whether a milder bottleneck than B16 can preserve scene diversity while still limiting abnormal trajectory copying.

## Files

```text
highway_anomaly/model_recon_pred_bottleneck_v3.py
highway_anomaly/train_recon_pred_bottleneck_v3.py
fusion_eval_dataset_recon_pred_bottleneck_v3.py
```

## Checkpoints

```text
highway_anomaly/checkpoints/transformer_recon_pred_bottleneck_v3_L32_H8_B32.pth
highway_anomaly/checkpoints/scaler_recon_pred_bottleneck_v3_L32_H8_B32.pkl
```

## Evaluation Command

```powershell
python fusion_eval_dataset_recon_pred_bottleneck_v3.py --project_root highway_anomaly --tracks_csv outputs/human_tracks.csv --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask --seq_len 32 --pred_len 8 --bottleneck_dim 32 --macro --lifecycle_align --output_csv outputs/fusion_dataset_scores_recon_pred_bottleneck_v3_L32_H8_B32_align.csv
```

## Metrics

Two B32 evaluations were observed because the checkpoint/output was overwritten during repeated runs.

```text
B32 run-1:
  Micro AUC = 0.7714
  Macro AUC = 0.7413

B32 run-2:
  Micro AUC = 0.7632
  Macro AUC = 0.7641
```

For comparison:

```text
V2 L32/H8 lifecycle aligned:
  Micro AUC = 0.8023
  Macro AUC = 0.7827

V2c weighted L20/H5 + L32/H8:
  Micro AUC = 0.8101
  Macro AUC = 0.8157

V3 Bottleneck L32/H8/B16:
  Micro AUC = 0.8093
  Macro AUC = 0.7542
```

## Interpretation

B32 does not recover the macro robustness lost by B16, and it also lowers micro AUC.

This means the fixed bottleneck route should not be continued as the main upgrade direction in the current backend.

The useful research conclusion is:

```text
Capacity control is a reasonable hypothesis, but fixed bottleneck compression is not well matched to the current scene-diverse trajectory feature distribution.
```

## Decision

Keep bottleneck as a documented negative ablation.

The current main model remains:

```text
V2c weighted fusion:
score = 0.3 * L20/H5 + 0.7 * L32/H8
Micro AUC = 0.8101
Macro AUC = 0.8157
```
