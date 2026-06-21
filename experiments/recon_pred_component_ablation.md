# ReconPred Component Ablation

## Purpose

This experiment isolates the contribution of the two scoring heads in the trajectory backend:

```text
prediction-only:
  score = 0.0 * reconstruction_error + 1.0 * prediction_error

reconstruction-only:
  score = 1.0 * reconstruction_error + 0.0 * prediction_error

reconstruction + prediction:
  score = 0.4 * reconstruction_error + 0.6 * prediction_error
```

The model and scaler are kept fixed. Only inference-time scoring weights change.

## Runner

```powershell
python scripts/run_recon_pred_component_ablation.py
```

Optional parameters:

```powershell
python scripts/run_recon_pred_component_ablation.py `
  --project_root . `
  --tracks_csv outputs\human_tracks.csv `
  --mask_dir D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask `
  --model_name transformer_recon_pred.pth `
  --scaler_name scaler_recon_pred.pkl `
  --pred_len 5
```

## Outputs

```text
outputs/recon_pred_component_ablation_summary.csv
outputs/fusion_dataset_scores_recon_pred_prediction_only.csv
outputs/fusion_dataset_scores_recon_pred_reconstruction_only.csv
outputs/fusion_dataset_scores_recon_pred_reconstruction_prediction.csv
outputs/research_logs/reconpred_component_prediction_only.log
outputs/research_logs/reconpred_component_reconstruction_only.log
outputs/research_logs/reconpred_component_reconstruction_prediction.log
```

## Reporting Table

After running the script, copy the values from:

```text
outputs/recon_pred_component_ablation_summary.csv
```

## Full Optimization Ablation

For the cumulative optimization table used to reproduce the stronger V2c line, run:

```powershell
python scripts/run_recon_pred_optimization_ablation.py
```

This evaluates:

```text
1. L20/H5 checkpoint-selected
2. L32/H8 checkpoint-selected
3. Multi-scale max(L20,L32)
4. V2c weighted 0.3 L20 + 0.7 L32
5. V2c + joint gate
6. V2c + joint gate + gaussian(5)
7. V2c + joint gate + gaussian(5) + prefix15
```

Summary output:

```text
outputs/recon_pred_optimization_ablation_summary.csv
```

## Full-Pipeline Head Ablation

For the requested head ablation under the same optimized final pipeline, run:

```powershell
python scripts/run_recon_pred_fullopt_head_ablation.py
```

This keeps the following fixed:

```text
L20/H5 checkpoint = epoch 40
L32/H8 checkpoint = epoch 40
scale fusion = 0.3 * L20 + 0.7 * L32
postprocess = joint gate + gaussian(5) + prefix15
```

and only changes the head score:

```text
prediction only
reconstruction only
reconstruction + prediction
```

Summary output:

```text
outputs/recon_pred_fullopt_head_ablation_summary.csv
```

Suggested paper table:

```text
Method                         Recon Weight   Pred Weight   Micro AUC   Macro AUC
Prediction only                0.0            1.0           TBD         TBD
Reconstruction only            1.0            0.0           TBD         TBD
Reconstruction + prediction    0.4            0.6           TBD         TBD
```
