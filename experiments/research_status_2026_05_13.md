# Research Status - 2026-05-13

## Current Stage

The project has moved from pure SEA-RAFT optical-flow residual analysis to a trajectory anomaly backend with reconstruction-prediction modeling and multi-scale score fusion.

The current paper-facing main backend result is:

```text
Checkpoint-selected ReconPred V2c weighted fusion without lifecycle alignment:
score = 0.3 * L20/H5 + 0.7 * L32/H8
L20 checkpoint = epoch 40
L32 checkpoint = epoch 40
Micro AUC = 0.8285
Macro AUC = 0.8445
```

This should be treated as the main backend result for writing, comparison, and follow-up analysis.

The current strongest full-system refined result is:

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15
L20 checkpoint = epoch 40
L32 checkpoint = epoch 40
Micro AUC = 0.8500
Macro AUC = 0.8583
```

The micro-best refined variant is:

```text
Checkpoint-selected V2c
+ joint_gate + gaussian(5) + prefix15
L20 checkpoint = epoch 50
L32 checkpoint = epoch 40
Micro AUC = 0.8513
Macro AUC = 0.8460
```

## Completed Work

1. Built a reconstruction-prediction trajectory backend.

```text
past trajectory window -> shared Transformer encoder
                      -> reconstruction head
                      -> future prediction head
```

2. Evaluated lifecycle alignment for trajectory-level evidence propagation.

The new result is that lifecycle alignment is not always beneficial.
For the current frozen checkpoints, removing lifecycle alignment improves both L20/H5 and L32/H8, and gives the strongest V2c fusion result.

3. Tested multi-scale trajectory windows.

```text
L20/H5: anchor scale
L32/H8: long-context scale
```

The weighted L20/L32 fusion is stronger than single-scale or max fusion.
The current best version is the noalign weighted fusion setting.

4. Tested bottleneck capacity control.

```text
B16: Micro AUC = 0.8093, Macro AUC = 0.7542
B32: Micro AUC = 0.7632, Macro AUC = 0.7641
```

The bottleneck branch is useful as an ablation, but it should not replace V2c.

5. Tested inference-time postprocess stabilization and checkpoint selection.

```text
Checkpoint-selected V2c backend:
  Micro AUC = 0.8285
  Macro AUC = 0.8445

Checkpoint-selected V2c + joint_gate + gaussian(5) + prefix15:
  Micro AUC = 0.8500
  Macro AUC = 0.8583
```

The postprocess result is strong, and checkpoint selection is now a verified gain rather than a side detail.

6. Tested normalization and de-normalization style upgrades inspired by RTdetector.

Two variants were checked:

```text
Global inverse-transform scoring:
  evaluate errors after StandardScaler.inverse_transform

Window-level RTE:
  normalize each window by its own mean/std
  predict in normalized space
  de-normalize with the same window statistics
  compute loss/score in restored feature space
```

Results:

```text
Global raw-space scoring on checkpoint-selected V2c:
  0.8022 / 0.7978

Window-level RTE minimal branch:
  0.6911 / 0.7161
```

These results are clearly below the current norm-space ReconPred V2c line.
At the current stage, normalization/de-normalization does not help this 8D trajectory backend.

7. Tested context-calibrated trajectory score calibration.

The idea was to keep the current reconstruction-prediction model fixed and only calibrate
the anomaly score with normal-context quantiles.

The first prototype used:

```text
raw
global quantile calibration
scene-wise calibration
scene + speed-bin calibration
scene + speed-bin + area-change-bin calibration
```

on the checkpoint-selected `L20/H5 @ epoch 40` branch.

Results:

```text
raw                0.7929 / 0.8050
global             0.7929 / 0.8050
scene              0.7929 / 0.8050
scene_speed        0.7683 / 0.7665
scene_speed_area   0.7484 / 0.7672
```

The context-aware bucket variants did not improve the current backend.
Finer calibration by speed and area-change bins clearly reduced AUC.

8. Diagnosed the residual-motion branch and tested reliability filtering.

The current residual branch was found to be unstable as a standalone detector.

Initial diagnosis:

```text
Residual-only branch:
  Micro AUC = 0.4992
  Macro AUC = 0.4998

Direct fusion with the trajectory branch:
  slightly worse than human-only
```

Additional diagnosis showed three issues:

```text
1. proposal/front-end noise remains large
2. explanation scores are heavily collapsed toward near-0 / near-1
3. many residual regions still overlap with humans, so "extra residual"
   is not cleanly separated from human-related leftovers
```

We then tested simple reliability filtering on `unexplained_regions.csv`.

Best rule-based setting:

```text
overlap_duration
= low human-overlap + minimum duration filtering
```

This lifted the residual-assisted dataset fusion to:

```text
fused = 0.7580 / 0.7695
```

which is slightly better than the unfiltered residual fusion,
showing that the residual branch is not useless,
but strongly depends on proposal quality control.

When this filtered residual branch was fused with the current strongest trajectory systems:

```text
backend_best:
  human = 0.8266 / 0.8437
  fused = 0.8248 / 0.8465

fullsystem_best:
  human = 0.8461 / 0.8534
  fused = 0.8445 / 0.8563
```

So residual filtering can slightly help macro-AUC,
but still hurts micro-AUC and does not beat the current best trajectory-only full system.

## Main Research Claim

The strongest claim is not simply "we add a better model." The better framing is:

```text
Trajectory anomaly detection benefits from complementary temporal scales,
checkpoint-aware model selection, and score fusion more than from a fixed lifecycle alignment heuristic.
```

An optional system-facing extension is:

```text
Inference-time stabilization can further improve ranking,
especially when early-frame scores are unstable.
```

The project can be written as a staged improvement:

```text
AE reconstruction baseline
-> reconstruction-prediction backend
-> alignment vs noalign analysis
-> multi-scale weighted fusion
-> checkpoint-aware model selection
-> bottleneck and masked ablations
-> normalization / de-normalization ablations
-> context-calibrated scoring ablations
-> residual branch diagnosis and reliability filtering
-> inference-time stabilization
```

## Current Best Interpretation

L32 captures persistent abnormal motion patterns and gives strong global ranking.

L20 preserves medium-term motion detail and stabilizes scene-level performance.

Naive max fusion is too noisy because it preserves isolated peaks from either branch.

Weighted fusion works better because it blends long-context evidence with anchor-scale evidence while suppressing unstable peaks.

The latest noalign ablation suggests that the track-level propagation heuristic can over-expand noisy evidence.
The stronger result comes from preserving the raw frame-level score shape, selecting better training-stage checkpoints, and then fusing complementary scales.

The failed normalization experiments also suggest that this backend already uses fairly stable engineered trajectory features.
Unlike raw non-stationary time series, forcing window-level de-stationarization may remove useful absolute-scale anomaly cues.

The failed context-calibration prototype suggests that for this backend,
speed and area-related feature magnitudes are not merely nuisance context;
they also carry anomaly signal, so over-calibration can flatten useful ranking differences.

The residual branch behaves differently from the trajectory backend.
It is not yet reliable enough to serve as a main anomaly detector,
but after rule-based filtering it shows weak auxiliary value.
This suggests the next residual improvements should focus on front-end proposal quality,
human-zone subtraction, and reliability gating rather than on more complex score fusion.

## Next Work

1. Write the method section around checkpoint-selected V2c:

```text
Joint Reconstruction-Prediction Trajectory Modeling
Alignment vs Noalign Score Propagation
Multi-Scale Weighted Score Fusion
Checkpoint-Aware Model Selection
```

2. Prepare an ablation table:

```text
Baseline AE
ReconPred L20/H5 align
ReconPred L20/H5 noalign
ReconPred L32/H8 align
ReconPred L32/H8 noalign
Weighted 0.3 L20 + 0.7 L32 noalign
Checkpoint-selected weighted fusion
Bottleneck B16
Bottleneck B32
Masked timestep / feature / hybrid
```

3. Add qualitative cases:

```text
true positives improved by long-context and weighted fusion
false positives introduced by lifecycle propagation
failure cases, especially scene 09
```

4. Watch the environment warning:

```text
Current runs show a scikit-learn scaler version mismatch warning:
trained with 1.7.2, loaded with 1.5.1
```

It does not block the current experiments, but it should be cleaned up before final packaging.

5. Separate main result and enhanced result clearly:

```text
Main backend result:
  checkpoint-selected V2c noalign weighted fusion = 0.8285 / 0.8445

Enhanced postprocessed result:
  joint_gate + gaussian(5) + prefix15 = 0.8500 / 0.8583
```

6. Record normalization-related negative results explicitly:

```text
Global inverse-transform scoring:
  not helpful

Window-level RTE:
  clearly worse than the norm-space baseline
```

This is worth keeping in the experiment log because the idea is reasonable,
was directly motivated by RTdetector,
and has now been tested rather than merely discussed.

7. Record context-calibration negative results explicitly:

```text
Global / scene-only calibration:
  unchanged after video-level normalization

Scene + speed / scene + speed + area-change calibration:
  reduced AUC
```

So the current bucket-based context-calibration formulation should not be promoted
as a main upgrade line for the present benchmark.

8. Record residual-branch status clearly:

```text
Residual-only detection:
  near-random under the current pipeline

Filtered residual branch:
  slightly useful as auxiliary scene-level evidence
  still not good enough for the main final result
```

So the residual branch remains an important follow-up loop,
but its current role should be:

```text
under-repair auxiliary branch
not final headline branch
```
