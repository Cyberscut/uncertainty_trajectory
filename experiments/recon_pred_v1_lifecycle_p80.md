# ReconPred V1: Lifecycle-Aligned Track-P80 Scoring

## Purpose

This version freezes the first successful backend upgrade for later ablation.

The goal is to align the human trajectory backend with the object-lifecycle anomaly definition:

```text
If a trajectory object is judged anomalous, its visible lifecycle should provide anomaly evidence.
```

## Files

```text
highway_anomaly/model_recon_pred.py
highway_anomaly/dataset_recon_pred.py
highway_anomaly/train_recon_pred.py
fusion_eval_dataset_recon_pred.py
```

## Checkpoints

```text
highway_anomaly/checkpoints/transformer_recon_pred.pth
highway_anomaly/checkpoints/scaler_recon_pred.pkl
```

## Scoring

Although the model is trained with reconstruction and future prediction heads, this version uses reconstruction-only scoring at inference:

```text
score = 1.0 * reconstruction_error + 0.0 * prediction_error
```

Track-level evidence is aggregated by a robust percentile:

```text
track_score = p80(window_scores)
```

Lifecycle alignment uses a per-video track gate:

```text
align tracks whose track_score >= q90(track_scores in this video)
```

## Metrics

Dataset-level human-only AUC:

```text
Old AE baseline, no lifecycle alignment:
  Micro AUC = 0.7540
  Macro AUC = 0.7644

Old AE baseline, lifecycle alignment:
  Micro AUC = 0.7138
  Macro AUC = 0.7537

ReconPred V1, no lifecycle alignment:
  Micro AUC = 0.7993
  Macro AUC = 0.8124

ReconPred V1, lifecycle alignment:
  Micro AUC = 0.7848
  Macro AUC = 0.7889
```

## Interpretation

Prediction is useful as an auxiliary training task, but raw prediction error is noisy as a direct score.

The best V1 result comes from:

```text
multi-task ReconPred training
+ reconstruction-only inference
+ robust track-level p80 evidence
+ lifecycle alignment
```

The p80 aggregation works better than max / p99 because it emphasizes persistent abnormal evidence rather than single-frame spikes.
