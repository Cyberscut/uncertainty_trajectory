# ReconPred V2: Multi-Scale L8/L16 Ablation

## Purpose

This version tests whether shorter trajectory windows improve lifecycle-aligned human anomaly detection.

It is an ablation version and is kept separate from V1.

## Files

```text
highway_anomaly/train_recon_pred_scale_v2.py
fusion_eval_dataset_recon_pred_multiscale_v2.py
```

## Checkpoints

```text
highway_anomaly/checkpoints/transformer_recon_pred_v2_L8_H2.pth
highway_anomaly/checkpoints/scaler_recon_pred_v2_L8_H2.pkl

highway_anomaly/checkpoints/transformer_recon_pred_v2_L16_H4.pth
highway_anomaly/checkpoints/scaler_recon_pred_v2_L16_H4.pkl
```

## Evaluation Command

```powershell
python fusion_eval_dataset_recon_pred_multiscale_v2.py --project_root highway_anomaly --tracks_csv outputs/human_tracks.csv --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask --scales 8x2,16x4 --macro --lifecycle_align --output_csv outputs/fusion_dataset_scores_recon_pred_multiscale_v2_L8_L16_align.csv
```

## Metrics

```text
V1 single-scale L20/H5, lifecycle aligned:
  Micro AUC = 0.7848
  Macro AUC = 0.7889

V2 multi-scale L8/H2 + L16/H4, lifecycle aligned:
  Micro AUC = 0.7490
  Macro AUC = 0.7566

V2 L8/H2 branch only:
  Micro AUC = 0.7360

V2 L16/H4 branch only:
  Micro AUC = 0.7452
```

Scene-level V2 multi-scale AUC:

```text
Scene 01: 0.8456
Scene 02: 0.7135
Scene 03: 0.8623
Scene 04: 0.6877
Scene 05: 0.6981
Scene 06: 0.8107
Scene 07: 0.7463
Scene 08: 0.6452
Scene 09: 0.7949
Scene 10: 0.7011
Scene 11: 0.8726
Scene 12: 0.7012
```

## Interpretation

The current multi-scale implementation does not improve over V1.

Likely reasons:

```text
1. L8/H2 and L16/H4 are too local for lifecycle-level anomaly alignment.
2. Short windows amplify local detector jitter and trajectory noise.
3. Max fusion lets noisy short-scale peaks dominate the final score.
4. V1 L20/H5 better matches the duration of persistent abnormal trajectory evidence.
```

This does not reject multi-scale as an idea. It shows that naive short-scale max fusion is not enough.

Next multi-scale attempt should either:

```text
1. include L20/H5 as the anchor scale,
2. train L32/H8 for long-duration evidence,
3. use gated fusion instead of plain max,
4. keep V1 as the current main upgraded backend.
```
