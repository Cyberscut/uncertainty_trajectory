# Paper Results Writeup - Checkpoint Update - 2026-05-13

## Chinese

### Recommended Main Backend Result

```text
Checkpoint-selected V2c weighted fusion without lifecycle alignment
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

### Suggested Narrative

```text
The trajectory backend benefits not only from complementary temporal scales,
but also from checkpoint-aware model selection.

The optimal fusion weight remains stable at 0.3 / 0.7,
which indicates that the gain mainly comes from better training-stage selection
rather than from re-tuning the fusion rule itself.

Inference-time stabilization remains effective after checkpoint selection,
and the strongest practical system result is obtained by combining
joint gate, Gaussian smoothing, and a short warm-up prefix.
```

### Normalization-Related Negative Result

```text
We also tested RTdetector-inspired normalization and de-normalization variants.
Neither global inverse-transform scoring nor window-level RTE improved the trajectory backend.

Global raw-space scoring dropped to 0.8022 / 0.7978.
Window-level RTE dropped further to 0.6911 / 0.7161.

This suggests that the current 8D trajectory features already provide a stable modeling space,
and that forcing additional de-stationarization removes useful absolute-scale anomaly cues.
```

### Context-Calibration Negative Result

```text
We also tested a post-hoc context-calibrated scoring strategy,
including global, scene-wise, scene+speed, and scene+speed+area-change bucket calibration.

The global and scene-wise variants were unchanged under the current video-level normalization pipeline,
while the finer context buckets reduced AUC:

raw                0.7929 / 0.8050
scene_speed        0.7683 / 0.7665
scene_speed_area   0.7484 / 0.7672

This suggests that for the current trajectory backend,
speed and area-related magnitudes already carry useful anomaly evidence,
and aggressive post-hoc context compensation can suppress that signal.
```

### Residual-Branch Status

```text
We also revisited the residual-motion branch.
Under the current pipeline, residual-only detection is near-random,
and direct fusion slightly degrades the trajectory-only result.

After reliability filtering based on human overlap and residual duration,
the residual branch becomes mildly useful as auxiliary scene-level evidence:

unfiltered fused = 0.7532 / 0.7634
filtered fused   = 0.7580 / 0.7695

However, when fused with the current strongest trajectory backend,
it still fails to improve the overall headline result:

backend_best:
  human = 0.8266 / 0.8437
  fused = 0.8248 / 0.8465

fullsystem_best:
  human = 0.8461 / 0.8534
  fused = 0.8445 / 0.8563
```

This suggests that the residual branch should be treated as an important follow-up loop,
but not as part of the current final main result.
```

## English

### Recommended Main Backend Result

```text
Checkpoint-selected V2c weighted fusion without lifecycle alignment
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

### Suggested Narrative

```text
The trajectory backend benefits not only from complementary temporal scales,
but also from checkpoint-aware model selection.

The optimal fusion weight remains unchanged at 0.3 / 0.7,
which suggests that the improvement mainly comes from better checkpoint selection
rather than from further tuning the fusion coefficients.

Inference-time stabilization remains effective after checkpoint selection,
and the strongest practical system result is obtained by combining
joint gate, Gaussian smoothing, and a short warm-up prefix.
```

### Normalization-Related Negative Result

```text
We also evaluated RTdetector-inspired normalization/de-normalization variants.
Neither global inverse-transform scoring nor window-level RTE improved the trajectory backend.

Global raw-space scoring dropped to 0.8022 / 0.7978.
Window-level RTE dropped further to 0.6911 / 0.7161.

This suggests that the current 8D trajectory feature representation is already stable enough,
and that extra de-stationarization may remove anomaly-relevant absolute-scale information.
```

### Context-Calibration Negative Result

```text
We also evaluated a post-hoc context-calibrated scoring strategy,
including global, scene-wise, scene+speed, and scene+speed+area-change bucket calibration.

The global and scene-wise variants remained unchanged under the current video-level normalization pipeline,
while the finer context buckets reduced AUC:

raw                0.7929 / 0.8050
scene_speed        0.7683 / 0.7665
scene_speed_area   0.7484 / 0.7672

This suggests that for the current trajectory backend,
speed and area-related feature magnitudes are not only nuisance context,
but also part of the anomaly signal itself.
```

### Residual-Branch Status

```text
We also re-evaluated the residual-motion branch.
Under the current pipeline, residual-only detection is nearly random,
and direct fusion slightly degrades the trajectory-only result.

After reliability filtering based on human overlap and residual duration,
the residual branch becomes mildly useful as auxiliary scene-level evidence:

unfiltered fused = 0.7532 / 0.7634
filtered fused   = 0.7580 / 0.7695

However, when fused with the current strongest trajectory backend,
it still does not improve the final headline result:

backend_best:
  human = 0.8266 / 0.8437
  fused = 0.8248 / 0.8465

fullsystem_best:
  human = 0.8461 / 0.8534
  fused = 0.8445 / 0.8563
```

Therefore, the residual branch should be framed as an important future improvement loop,
not as part of the current final system headline.
```
