# Residual Branch Diagnosis - 2026-05-13

## Motivation

The trajectory backend has become relatively strong, so we revisited whether the residual-motion branch is still a bottleneck in the overall system.

The key question was:

```text
Is the residual branch inherently unhelpful,
or is it mainly being damaged by noisy front-end proposal generation and unreliable filtering?
```

## Initial Diagnosis

Dataset-level evaluation showed:

```text
Human AUC:    0.7540 / 0.7644
Residual AUC: 0.4992 / 0.4998
Fused AUC:    0.7532 / 0.7634
```

This means:

```text
Residual-only branch is almost random.
Direct fusion slightly hurts the overall result.
```

## Explanation-Branch Diagnosis

The explanation model was not simply underfitting.
It almost perfectly reproduced the pseudo labels:

```text
predicted_label accuracy vs pseudo_label = 0.9947
```

Its score distribution was highly collapsed:

```text
label=0:
  mean = 0.0186
  median = 0.0

label=1:
  mean = 0.9927
  q0.1 = 0.9998
```

Interpretation:

```text
The explanation model learned the pseudo-label rule very well,
but the pseudo-label task itself does not align with useful anomaly ranking.
```

So the problem is not mainly:

```text
MLP too weak
```

but rather:

```text
proposal quality noisy
+ task definition mismatch
```

## Residual Proposal Diagnosis

From the residual diagnosis pipeline:

```text
rows in explanation_scores.csv = 628196
video_name backfilled = 269394
missing video_name    = 358802
```

This already shows that the residual data pipeline is not fully clean.

Among unexplained residual regions:

```text
unexplained ratio      = 0.0139
near-human cover ratio = 0.3529
near-human IoU ratio   = 0.2941
```

So a substantial part of the so-called unexplained residual evidence is still close to humans,
which indicates that human-zone subtraction / proposal cleaning is incomplete.

## Rule-Based Reliability Filtering

We then skipped the noisy explanation aggregation chain
and directly filtered `unexplained_regions.csv` with simple reliability rules.

Tested variants:

```text
raw
overlap
duration
area
overlap_duration
strict
```

Best result:

```text
overlap_duration
kept_regions = 709
residual = 0.5018 / 0.5052
fused    = 0.7580 / 0.7695
```

This is still weak as a standalone detector,
but it is better than the unfiltered residual fusion:

```text
unfiltered fused = 0.7532 / 0.7634
filtered fused   = 0.7580 / 0.7695
```

So reliability filtering helps.

## Fusion with the Best Trajectory Branch

We then fused the filtered residual branch with the strongest trajectory systems.

### Backend-best trajectory branch

```text
human = 0.8266 / 0.8437
fused = 0.8248 / 0.8465
```

### Full-system-best trajectory branch

```text
human = 0.8461 / 0.8534
fused = 0.8445 / 0.8563
```

Interpretation:

```text
Filtered residual branch can slightly improve macro-AUC,
but it still reduces micro-AUC
and does not beat the current best trajectory-only system.
```

## Current Decision

```text
Do not include the residual branch in the current final headline result.
```

Current best headline result remains:

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15
Micro AUC = 0.8500
Macro AUC = 0.8583
```

## Follow-Up Direction

The residual branch is still important,
but the next work should focus on:

```text
1. front-end proposal quality
2. human-zone subtraction cleanup
3. residual reliability gating
4. better task definition for explanation labeling
```

The main lesson is:

```text
Residual branch is not yet good enough as a final fusion component,
but it is not a dead end.
Its future depends more on front-end cleaning than on adding more backend complexity.
```
