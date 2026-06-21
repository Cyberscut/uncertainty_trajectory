# ReconPred V2b: V1 Anchor L20/H5 + V2 Long L32/H8

## Purpose

This version tests whether the frozen V1 anchor scale can be combined with the V2 long scale.

It keeps version traceability:

```text
L20/H5 uses the frozen V1 checkpoint.
L32/H8 uses the V2 long-scale checkpoint.
```

## Files

```text
fusion_eval_dataset_recon_pred_v2b_anchor_long.py
fusion_eval_dataset_recon_pred_multiscale_v2.py
```

## Checkpoints

V1 anchor:

```text
highway_anomaly/checkpoints/transformer_recon_pred.pth
highway_anomaly/checkpoints/scaler_recon_pred.pkl
```

V2 long scale:

```text
highway_anomaly/checkpoints/transformer_recon_pred_v2_L32_H8.pth
highway_anomaly/checkpoints/scaler_recon_pred_v2_L32_H8.pkl
```

## Evaluation Command

```powershell
python fusion_eval_dataset_recon_pred_v2b_anchor_long.py --project_root highway_anomaly --tracks_csv outputs/human_tracks.csv --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask --macro --lifecycle_align --output_csv outputs/fusion_dataset_scores_recon_pred_v2b_L20_L32_align.csv
```

## Metrics

```text
V1 L20/H5 lifecycle aligned:
  Micro AUC = 0.7848
  Macro AUC = 0.7889

V2 L32/H8 lifecycle aligned:
  Micro AUC = 0.8023
  Macro AUC = 0.7827

V2b L20/H5 + L32/H8 lifecycle aligned:
  Micro AUC = 0.7977
  Macro AUC = 0.7918
```

Scene-level V2b AUC:

```text
Scene 01: 0.8787
Scene 02: 0.8953
Scene 03: 0.9043
Scene 04: 0.7702
Scene 05: 0.6710
Scene 06: 0.8323
Scene 07: 0.7785
Scene 08: 0.7197
Scene 09: 0.5253
Scene 10: 0.8052
Scene 11: 0.9643
Scene 12: 0.7569
```

## Interpretation

The long-scale L32/H8 branch gives the best micro AUC so far, which supports the lifecycle-alignment hypothesis:

```text
longer temporal context better captures persistent abnormal trajectory evidence.
```

The V2b anchor-long fusion gives the best macro AUC so far. It is more balanced across scenes than L32 alone, but plain max fusion slightly lowers micro AUC compared with L32-only.

Next ablation should test fusion rules:

```text
1. L32-only
2. max(L20, L32)
3. weighted average, e.g. 0.3 * L20 + 0.7 * L32
4. gated fusion: use L32 as default, let L20 override only when sufficiently high
```
