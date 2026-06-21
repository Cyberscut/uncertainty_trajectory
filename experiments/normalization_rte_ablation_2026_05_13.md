# Normalization and RTE Ablation - 2026-05-13

## Motivation

We examined whether RTdetector-style normalization and de-normalization could improve the trajectory anomaly backend.

The motivation was:

```text
standardize the input sequence
learn reconstruction / prediction in a stabilized space
restore the output to the original feature scale
score anomaly in the restored space
```

This idea is reasonable for non-stationary time series, but it must be verified for 8D trajectory features.

## Variant 1: Global Raw-Space Scoring

This variant keeps the current training pipeline, but changes scoring:

```text
global StandardScaler transform
-> model output
-> StandardScaler.inverse_transform
-> compute error in raw feature space
```

Result on checkpoint-selected V2c:

```text
Norm-space V2c:
  Micro AUC = 0.8271
  Macro AUC = 0.8372

Raw-space V2c:
  Micro AUC = 0.8022
  Macro AUC = 0.7978
```

Conclusion:

```text
Simply moving scoring from normalized space back to raw space is harmful.
```

## Variant 2: Window-Level RTE

This variant follows the RTdetector idea more faithfully:

```text
for each trajectory window:
  compute window mean/std
  normalize the past window with its own statistics
  predict reconstruction/future in normalized space
  de-normalize output with the same window statistics
  compute reconstruction/prediction error in restored feature space
```

Implementation was placed in an isolated branch of files so the original backend remains untouched:

```text
highway_anomaly/dataset_recon_pred_rte.py
highway_anomaly/model_recon_pred_rte.py
highway_anomaly/train_recon_pred_rte.py
fusion_eval_dataset_recon_pred_rte.py
scripts/run_recon_pred_rte_minimal.py
```

Minimal result:

```text
Recon+Pred RTE Human-only AUC:
  Micro AUC = 0.6911
  Macro AUC = 0.7161
```

## Comparison to Current Best Line

Current best backend:

```text
Checkpoint-selected V2c noalign weighted fusion
L20@40 + L32@40
Micro AUC = 0.8285
Macro AUC = 0.8445
```

Current best full-system result:

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15
Micro AUC = 0.8500
Macro AUC = 0.8583
```

Compared with these:

```text
Global raw-space scoring:
  0.8022 / 0.7978

Window-level RTE:
  0.6911 / 0.7161
```

Both normalization/de-normalization variants are clearly worse.

## Interpretation

The negative result is meaningful.

Possible explanation:

```text
The current 8D trajectory feature space is already fairly stable and engineered.
Window-level de-stationarization may suppress absolute-scale cues
that are actually useful for anomaly discrimination.
```

This differs from raw non-stationary sensor/time-series settings, where RTdetector-style normalization can be more beneficial.

## Decision

```text
Do not continue normalization/de-normalization as a main upgrade direction
for the current trajectory backend.
```

Keep this as a documented negative ablation:

```text
reasonable idea
explicitly tested
does not improve the current benchmark
```
