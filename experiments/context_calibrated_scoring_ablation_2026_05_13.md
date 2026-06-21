# Context-Calibrated Scoring Ablation - 2026-05-13

## Motivation

We tested whether trajectory anomaly scores should be calibrated by normal-context statistics,
instead of being used directly as raw reconstruction-prediction errors.

The target idea was:

```text
same error magnitude
may have different meaning under different context
```

For example:

```text
different scenes
different motion-speed regimes
different area-change variability
```

## First Prototype

We deliberately started with a lightweight post-hoc version:

```text
keep the current model fixed
build calibration memory on normal training windows
calibrate score by context-conditioned quantiles
```

Base branch used for the prototype:

```text
L20/H5 checkpoint-selected branch
epoch 40
recon_weight = 0.4
pred_weight  = 0.6
```

## Variants

The following variants were evaluated:

```text
raw
global
scene
scene + speed_bin
scene + speed_bin + area_change_bin
```

with bucket quantile calibration built from normal training windows.

## Results

```text
raw                0.7929 / 0.8050
global             0.7929 / 0.8050
scene              0.7929 / 0.8050
scene_speed        0.7683 / 0.7665
scene_speed_area   0.7484 / 0.7672
```

## Interpretation

Two observations are important:

### 1. Global and scene-wise calibration were unchanged

This is expected under the current evaluation pipeline:

```text
if calibration only rescales scores by a near-constant factor
and scores are later normalized per video
the final ranking may remain unchanged
```

So these variants did not create a meaningful new ranking signal.

### 2. Finer context buckets reduced AUC

Adding:

```text
speed_bin
area_change_bin
```

made the result worse.

This suggests that for the current trajectory backend:

```text
speed and area-related magnitudes are not merely nuisance context
they also contain anomaly-discriminative information
```

When these signals are over-calibrated away, ranking quality drops.

## Decision

```text
Do not continue the current bucket-based context-calibrated scoring formulation
as a main upgrade direction.
```

This is still a valuable negative result:

```text
reasonable idea
carefully tested
not beneficial in the present pipeline
```
