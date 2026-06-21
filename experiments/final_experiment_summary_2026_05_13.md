# Final Experiment Summary - 2026-05-13

## 1. Recommended Headline Results

### Main Backend Result

```text
Checkpoint-selected ReconPred V2c weighted fusion
without lifecycle alignment

score = 0.3 * L20/H5 + 0.7 * L32/H8
L20 checkpoint = epoch 40
L32 checkpoint = epoch 40

Micro AUC = 0.8285
Macro AUC = 0.8445
```

### Recommended Full-System Result

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15

L20 checkpoint = epoch 40
L32 checkpoint = epoch 40

Micro AUC = 0.8500
Macro AUC = 0.8583
```

### Micro-Best Supplemental Result

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15

L20 checkpoint = epoch 50
L32 checkpoint = epoch 40

Micro AUC = 0.8513
Macro AUC = 0.8460
```

## 2. Main Positive Findings

### Reconstruction + Prediction beats plain AE

The trajectory backend should be centered on:

```text
shared encoder
+ reconstruction head
+ future prediction head
```

rather than pure reconstruction alone.

### Multi-scale fusion is effective

The most useful two-scale combination is:

```text
L20/H5 + L32/H8
```

with:

```text
weighted fusion > naive max fusion
```

and the stable best weight remains:

```text
0.3 * L20 + 0.7 * L32
```

### Noalign is better than lifecycle alignment

For the current frozen checkpoints:

```text
removing lifecycle alignment improves the strongest V2c result
```

So lifecycle propagation should not be treated as a default assumption.

### Checkpoint selection is a real gain

Best single-scale checkpoints:

```text
L32/H8:
  best epoch = 40
  0.8256 / 0.8231

L20/H5:
  best macro epoch = 40
  best micro epoch = 50
```

This directly improved the fused backend from:

```text
0.8162 / 0.8347
```

to:

```text
0.8285 / 0.8445
```

without changing the architecture.

### Inference-time stabilization is still useful

The strongest refinement combination remains:

```text
joint_gate + gaussian(5) + prefix15
```

and lifts the checkpoint-selected system to:

```text
0.8500 / 0.8583
```

## 3. Negative or Non-Beneficial Results

### Bottleneck branch

```text
B16 = 0.8093 / 0.7542
B32 = 0.7632 / 0.7641
```

Useful as ablation, not as main path.

### Masked reconstruction

Tested:

```text
timestep mask
feature mask
hybrid mask
stability score
```

Best masked result still remained clearly below the current main backend.

### RTdetector-style normalization / de-normalization

Tested:

```text
global inverse-transform scoring
window-level RTE
```

Results:

```text
global raw-space scoring = 0.8022 / 0.7978
window-level RTE         = 0.6911 / 0.7161
```

Conclusion:

```text
not suitable for the current 8D trajectory backend
```

### Context-calibrated score calibration

Tested:

```text
raw
global
scene
scene + speed_bin
scene + speed_bin + area_change_bin
```

Results:

```text
raw                0.7929 / 0.8050
global             0.7929 / 0.8050
scene              0.7929 / 0.8050
scene_speed        0.7683 / 0.7665
scene_speed_area   0.7484 / 0.7672
```

Conclusion:

```text
current bucket-based calibration does not help
```

## 4. Residual Branch Status

### Current diagnosis

Residual-only branch:

```text
0.4992 / 0.4998
```

Direct fusion with the trajectory branch:

```text
slightly worse than human-only
```

### What is going wrong

The main issues are:

```text
1. front-end proposal noise is large
2. explanation score distribution is collapsed
3. human-related leftovers still leak into unexplained residual regions
4. data-pipeline consistency is imperfect
```

### Reliability filtering helps a little

Best rule-based residual filter:

```text
overlap_duration
```

Result:

```text
filtered fused residual setup = 0.7580 / 0.7695
```

which is better than the unfiltered residual fusion,
so the residual branch is not useless.

### But it still should not enter the current main result

When fused with the strongest human trajectory systems:

```text
backend_best:
  human = 0.8266 / 0.8437
  fused = 0.8248 / 0.8465

fullsystem_best:
  human = 0.8461 / 0.8534
  fused = 0.8445 / 0.8563
```

Interpretation:

```text
filtered residual branch can slightly help macro-AUC,
but still hurts micro-AUC
and does not beat the current best trajectory-only system
```

So the residual branch should be treated as:

```text
important follow-up loop
not current headline result
```

## 5. Recommended Paper Framing

### Main method

```text
Joint reconstruction-prediction trajectory modeling
+ noalign score propagation
+ multi-scale weighted fusion
+ checkpoint-aware model selection
```

### Practical enhancement

```text
inference-time stabilization
(joint gate + Gaussian smoothing + short warm-up suppression)
```

### Residual branch framing

```text
auxiliary branch under repair
useful for future system expansion
not mature enough for the present final fusion headline
```

## 6. Recommended Result Table Layout

### Table A: Main trajectory backend

```text
AE baseline
ReconPred L20/H5
ReconPred L32/H8
L20/L32 weighted fusion
checkpoint-selected weighted fusion
```

### Table B: Negative ablations

```text
bottleneck
masked reconstruction
RTE
context calibration
```

### Table C: Inference-time refinement

```text
base V2c
joint_gate
joint_gate + gaussian
joint_gate + gaussian + prefix15
```

### Table D: Residual branch diagnosis

```text
human-only
residual-only
unfiltered fusion
filtered residual fusion
best-human + filtered residual
```

## 7. Final Decision

The current project should be summarized as:

```text
Trajectory backend is already strong and forms the core contribution.
Checkpoint-aware selection and postprocess stabilization produce the strongest final result.
Residual motion remains an important but unfinished auxiliary loop.
```
