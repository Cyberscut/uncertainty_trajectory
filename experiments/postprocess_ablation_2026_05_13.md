# Postprocess Ablation - 2026-05-13

## Base Result

Current checkpoint-selected backend base:

```text
V2c noalign weighted fusion
score = 0.3 * L20/H5 + 0.7 * L32/H8
L20 checkpoint = epoch 40
L32 checkpoint = epoch 40
Micro AUC = 0.8285
Macro AUC = 0.8445
```

## Prefix Suppression

Simple prefix suppression improves the base result strongly:

```text
Zero first 32 frames:
Micro AUC = 0.8279
Macro AUC = 0.8542
```

This shows a strong early-frame bias in the current frame-level score curve.

However, prefix-only suppression is hard to justify as a general method because:

```text
The first 32 frames still contain real positives.
```

From the prefix analysis:

```text
Prefix region (<32):
  total = 3424
  gt1   = 342
  gt0   = 3082
```

So prefix zeroing is effective, but it is partly tied to dataset-specific temporal bias.

## Dynamic Track-Count Gating

We tested a more explainable dynamic strategy:

```text
track_gate + prefix
```

Best setting:

```text
joint_gate
gaussian sigma = 5
prefix zero length = 15
```

Metrics:

```text
Micro AUC = 0.8500
Macro AUC = 0.8583
```

Interpretation:

```text
This version gives the best micro AUC among tested postprocess variants,
while remaining more methodologically defensible than zeroing a fixed 32-frame prefix.
```

## Comparison

```text
Checkpoint-selected base V2c:                0.8285 / 0.8445
Checkpoint-selected + joint gate:            0.8417 / 0.8457
Checkpoint-selected + joint gate + g(5):     0.8484 / 0.8546
Checkpoint-selected + joint gate + g(5)+p15: 0.8500 / 0.8583
```

## Recommended Paper Framing

Use two levels of result reporting:

```text
Main method result:
  V2c noalign weighted fusion

Optional enhanced deployment result:
  track-count-aware warm-up suppression
```

Reason:

```text
The main method should stay centered on the trajectory model and cross-scale fusion.
The postprocess can be presented as a practical inference-time stabilization step.
```

## Current Decision

For a pure model-side paper table:

```text
Use V2c noalign weighted fusion as the primary backend result.
```

For a system or engineering-oriented result table:

```text
Add checkpoint-selected joint_gate + gaussian(5) + prefix15
as the best inference-time stabilized result.
```

Avoid using prefix32 zeroing as the sole final headline result unless you explicitly frame it as a dataset-specific postprocess ablation.
