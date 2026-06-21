# ReconPred V2c: Anchor-Long Fusion Ablation

## Purpose

This version tests fusion rules for:

```text
V1 anchor scale: L20/H5
V2 long scale:   L32/H8
```

It does not train new models. It reuses frozen checkpoints and only changes score fusion.

## Files

```text
fusion_eval_dataset_recon_pred_v2c_fusion_ablation.py
```

## Input Scores

```text
outputs/fusion_dataset_scores_recon_pred_v2b_L20_L32_align.csv
outputs/fusion_dataset_scores_recon_pred_v2b_L20_L32_noalign.csv
```

## Metrics

Previous versions:

```text
V1 L20/H5 lifecycle aligned:
  Micro AUC = 0.7848
  Macro AUC = 0.7889

V2 L32/H8 lifecycle aligned:
  Micro AUC = 0.8023
  Macro AUC = 0.7827

V2b max(L20, L32) lifecycle aligned:
  Micro AUC = 0.7977
  Macro AUC = 0.7918
```

V2c fusion ablation on lifecycle-aligned input:

```text
L32-only from V2b score table:
  Micro AUC = 0.8009
  Macro AUC = 0.7818

Weighted 0.1 * L20 + 0.9 * L32:
  Micro AUC = 0.8098
  Macro AUC = 0.8116

Weighted 0.2 * L20 + 0.8 * L32:
  Micro AUC = 0.8102
  Macro AUC = 0.8146

Weighted 0.3 * L20 + 0.7 * L32:
  Micro AUC = 0.8101
  Macro AUC = 0.8157

Weighted 0.4 * L20 + 0.6 * L32:
  Micro AUC = 0.8097
  Macro AUC = 0.8161

Weighted 0.5 * L20 + 0.5 * L32:
  Micro AUC = 0.8084
  Macro AUC = 0.8154

Gated L20 override at 0.85:
  Micro AUC = 0.8002
  Macro AUC = 0.7909

Scene-weighted:
  Micro AUC = 0.8084
  Macro AUC = 0.8147
```

V2c fusion ablation on noalign input:

```text
L32-only:
  Micro AUC = 0.8120
  Macro AUC = 0.8240

Max(L20, L32):
  Micro AUC = 0.8077
  Macro AUC = 0.8267

Weighted 0.1 * L20 + 0.9 * L32:
  Micro AUC = 0.8148
  Macro AUC = 0.8328

Weighted 0.2 * L20 + 0.8 * L32:
  Micro AUC = 0.8158
  Macro AUC = 0.8343

Weighted 0.3 * L20 + 0.7 * L32:
  Micro AUC = 0.8162
  Macro AUC = 0.8347

Weighted 0.4 * L20 + 0.6 * L32:
  Micro AUC = 0.8159
  Macro AUC = 0.8334

Weighted 0.5 * L20 + 0.5 * L32:
  Micro AUC = 0.8150
  Macro AUC = 0.8314

Scene-weighted:
  Micro AUC = 0.8154
  Macro AUC = 0.8319

Gated L20 override at 0.85:
  Micro AUC = 0.8110
  Macro AUC = 0.8247
```

## Selected V2c Main Result

The recommended main V2c setting is:

```text
score = 0.3 * L20/H5 + 0.7 * L32/H8
```

Reason:

```text
On noalign input, it gives the best micro AUC and the best macro AUC among the tested weighted settings.
It is also stronger than L32-only, max fusion, scene-weighted fusion, and the previous lifecycle-aligned main result.
```

Original frozen-checkpoint V2c result:

```text
Micro AUC = 0.8162
Macro AUC = 0.8347
```

Checkpoint-selected V2c result:

```text
L20 checkpoint = epoch 40
L32 checkpoint = epoch 40
Micro AUC = 0.8285
Macro AUC = 0.8445
```

Micro-best checkpoint-selected variant:

```text
L20 checkpoint = epoch 50
L32 checkpoint = epoch 40
Micro AUC = 0.8312
Macro AUC = 0.8335
```

## Interpretation

The fusion ablation shows that L20 and L32 are complementary:

```text
L32 captures persistent long-range abnormal evidence.
L20 preserves mid-term trajectory details and stabilizes scene-level performance.
```

Naive max fusion is too aggressive because it keeps noisy peaks from either scale.

Weighted fusion works better because it blends stable long-context evidence with anchor-scale evidence while suppressing isolated peaks.

An important update from the new noalign runs is:

```text
Lifecycle alignment is not a universal gain.
For the current frozen checkpoints, removing lifecycle alignment improves both L32-only and V2c weighted fusion.
```

The fusion sweep on checkpoint-selected inputs still prefers the same weight:

```text
0.3 * L20/H5 + 0.7 * L32/H8
```

Therefore the paper-facing main backend should now use:

```text
No lifecycle alignment
0.3 * L20/H5 + 0.7 * L32/H8
L20@epoch40 + L32@epoch40
```
