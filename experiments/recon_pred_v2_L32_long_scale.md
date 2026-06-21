# ReconPred V2: Long-Scale L32/H8

## Purpose

This version tests whether a long observation window provides better lifecycle-level anomaly evidence.

## Checkpoints

```text
highway_anomaly/checkpoints/transformer_recon_pred_v2_L32_H8.pth
highway_anomaly/checkpoints/scaler_recon_pred_v2_L32_H8.pkl
```

## Evaluation Command

```powershell
python fusion_eval_dataset_recon_pred_multiscale_v2.py --project_root highway_anomaly --tracks_csv outputs/human_tracks.csv --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask --scales 32x8 --macro --lifecycle_align --output_csv outputs/fusion_dataset_scores_recon_pred_v2_L32_align.csv
```

## Metrics

```text
V1 L20/H5 lifecycle aligned:
  Micro AUC = 0.7848
  Macro AUC = 0.7889

V2 L8/H2 + L16/H4 lifecycle aligned:
  Micro AUC = 0.7490
  Macro AUC = 0.7566

V2 L32/H8 lifecycle aligned:
  Micro AUC = 0.8023
  Macro AUC = 0.7827
```

Scene-level V2 L32/H8 AUC:

```text
Scene 01: 0.9015
Scene 02: 0.9438
Scene 03: 0.8545
Scene 04: 0.7708
Scene 05: 0.6693
Scene 06: 0.8259
Scene 07: 0.7778
Scene 08: 0.6662
Scene 09: 0.5253
Scene 10: 0.8452
Scene 11: 0.8355
Scene 12: 0.7772
```

## Interpretation

Long-scale L32/H8 improves micro AUC over V1, showing that lifecycle-level anomaly detection benefits from longer temporal evidence.

The macro AUC is slightly lower than V1, meaning the long scale helps many frames globally but is not uniformly better across all scenes.

This supports a new V2b direction:

```text
V1 L20/H5 anchor + V2 L32/H8 long evidence
```

Short scales are not used as the main branch because L8/H2 and L16/H4 amplified local noise.
