# ReconPred V3: Bottleneck L32/H8

## Purpose

This version tests whether an explicit latent bottleneck can prevent the backend from copying abnormal trajectories too easily.

It is inspired by the DADA-style idea:

```text
Reconstruction models should not have unlimited capacity.
If the information channel is too wide, abnormal trajectories may also be reconstructed well.
```

## Files

```text
highway_anomaly/model_recon_pred_bottleneck_v3.py
highway_anomaly/train_recon_pred_bottleneck_v3.py
fusion_eval_dataset_recon_pred_bottleneck_v3.py
```

## Checkpoints

```text
highway_anomaly/checkpoints/transformer_recon_pred_bottleneck_v3_L32_H8_B16.pth
highway_anomaly/checkpoints/scaler_recon_pred_bottleneck_v3_L32_H8_B16.pkl
highway_anomaly/checkpoints/transformer_recon_pred_bottleneck_v3_L32_H8_B32.pth
highway_anomaly/checkpoints/scaler_recon_pred_bottleneck_v3_L32_H8_B32.pkl
```

## Training Command

```powershell
python highway_anomaly\train_recon_pred_bottleneck_v3.py --seq_len 32 --pred_len 8 --bottleneck_dim 16 --epochs 30 --patience 5
python highway_anomaly\train_recon_pred_bottleneck_v3.py --seq_len 32 --pred_len 8 --bottleneck_dim 32 --epochs 30 --patience 5
```

## Evaluation Command

```powershell
python fusion_eval_dataset_recon_pred_bottleneck_v3.py --project_root highway_anomaly --tracks_csv outputs/human_tracks.csv --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask --macro --lifecycle_align --output_csv outputs/fusion_dataset_scores_recon_pred_bottleneck_v3_L32_H8_B16_align.csv
python fusion_eval_dataset_recon_pred_bottleneck_v3.py --project_root highway_anomaly --tracks_csv outputs/human_tracks.csv --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask --seq_len 32 --pred_len 8 --bottleneck_dim 32 --macro --lifecycle_align --output_csv outputs/fusion_dataset_scores_recon_pred_bottleneck_v3_L32_H8_B32_align.csv
```

## Metrics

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

V3 Bottleneck L32/H8/B32:
  Micro AUC = 0.7632
  Macro AUC = 0.7641
```

Scene-level V3 B16 AUC:

```text
Scene 01: 0.8877
Scene 02: 0.6815
Scene 03: 0.8858
Scene 04: 0.7933
Scene 05: 0.7388
Scene 06: 0.8136
Scene 07: 0.7364
Scene 08: 0.7857
Scene 09: 0.4638
Scene 10: 0.7470
Scene 11: 0.7560
Scene 12: 0.7605
```

Scene-level V3 B32 AUC:

```text
Scene 01: 0.8509
Scene 02: 0.8332
Scene 03: 0.8435
Scene 04: 0.7234
Scene 05: 0.6853
Scene 06: 0.8421
Scene 07: 0.7828
Scene 08: 0.7017
Scene 09: 0.5253
Scene 10: 0.8015
Scene 11: 0.8291
Scene 12: 0.7508
```

## Interpretation

Bottleneck B16 gives high micro AUC, close to the current best, but macro AUC drops clearly.
Bottleneck B32 does not recover the lost robustness. It improves some scenes such as 02 and 11, but it hurts the global frame ranking and remains below the V2c weighted fusion baseline.

This means:

```text
Capacity control is useful as an ablation,
but a fixed latent bottleneck is not the best mainline model for this dataset.
```

Therefore, neither B16 nor B32 should replace V2c as the main model.

The result is still useful as an ablation:

```text
Explicit capacity control was tested, but the stronger result comes from multi-scale weighted reconstruction-prediction fusion.
```

## Current Recommendation

Use V2c as the paper-facing main backend:

```text
score = 0.3 * L20/H5 + 0.7 * L32/H8
Micro AUC = 0.8101
Macro AUC = 0.8157
```

Use V3 bottleneck as an ablation:

```text
B16 shows that restricting capacity can maintain strong micro AUC,
but the macro drop and B32 failure show that bottleneck-only control is unstable.
```
