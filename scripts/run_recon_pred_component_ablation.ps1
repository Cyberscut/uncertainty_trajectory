param(
    [string]$PythonExe = "python",
    [string]$ProjectRoot = "D:\scut_project\github_projects\SEA-RAFT-main",
    [string]$MaskDir = "D:\scut_project\datasets\shanghaitech\shanghaitech\testing\test_frame_mask",
    [string]$TracksCsv = "outputs\human_tracks.csv",
    [string]$ModelName = "transformer_recon_pred.pth",
    [string]$ScalerName = "scaler_recon_pred.pkl",
    [int]$PredLen = 5
)

$ErrorActionPreference = "Stop"

Set-Location $ProjectRoot

$logDir = Join-Path $ProjectRoot "outputs\research_logs"
$summaryPath = Join-Path $ProjectRoot "outputs\recon_pred_component_ablation_summary.csv"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Require-Path {
    param(
        [string]$PathText,
        [string]$Label
    )

    if (-not (Test-Path $PathText)) {
        throw ("Missing " + $Label + ": " + $PathText)
    }
}

function Invoke-AblationRun {
    param(
        [string]$Name,
        [double]$ReconWeight,
        [double]$PredWeight,
        [string]$OutputCsv
    )

    $logPath = Join-Path $logDir ($Name + ".log")
    $errPath = Join-Path $logDir ($Name + "." + $PID + ".stderr.tmp.log")
    $args = @(
        "fusion_eval_dataset_recon_pred.py",
        "--project_root", "highway_anomaly",
        "--tracks_csv", $TracksCsv,
        "--mask_dir", $MaskDir,
        "--pred_len", ([string]$PredLen),
        "--recon_weight", ([string]$ReconWeight),
        "--pred_weight", ([string]$PredWeight),
        "--model_name", $ModelName,
        "--scaler_name", $ScalerName,
        "--macro",
        "--output_csv", $OutputCsv
    )

    Write-Host ("Running " + $Name)
    Write-Host ("Log: " + $logPath)

    $header = @(
        ("=" * 80),
        $Name,
        ("Time: " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss")),
        ("Workdir: " + $ProjectRoot),
        ("Command: " + $PythonExe + " " + ($args -join " ")),
        ("=" * 80)
    )
    $header | Out-File -FilePath $logPath -Encoding utf8

    $proc = Start-Process -FilePath $PythonExe -ArgumentList $args -WorkingDirectory $ProjectRoot -RedirectStandardOutput $logPath -RedirectStandardError $errPath -NoNewWindow -PassThru -Wait
    if ($proc.ExitCode -ne 0) {
        Write-Host ("Step failed: " + $Name)
        Write-Host ("See log: " + $logPath)
        if (Test-Path $errPath) {
            Write-Host ("See stderr: " + $errPath)
        }
        exit $proc.ExitCode
    }

    if (Test-Path $errPath) {
        $stderrText = Get-Content -LiteralPath $errPath -Raw
        if ($null -ne $stderrText -and $stderrText.Trim().Length -gt 0) {
            Add-Content -LiteralPath $logPath ""
            Add-Content -LiteralPath $logPath "[stderr]"
            Add-Content -LiteralPath $logPath $stderrText
        }
        Remove-Item -LiteralPath $errPath -Force
    }

    $logText = Get-Content -LiteralPath $logPath -Raw
    $microMatch = [regex]::Match($logText, "Recon\+Pred Human-only AUC: ([0-9.]+)")
    $macroMatch = [regex]::Match($logText, "Macro Recon\+Pred Human-only AUC: ([0-9.]+)")
    if (-not $microMatch.Success -or -not $macroMatch.Success) {
        throw ("Could not parse AUC metrics from " + $logPath)
    }

    [PSCustomObject]@{
        method = $Name
        recon_weight = $ReconWeight
        pred_weight = $PredWeight
        micro_auc = [double]$microMatch.Groups[1].Value
        macro_auc = [double]$macroMatch.Groups[1].Value
        output_csv = $OutputCsv
        log_path = ("outputs/research_logs/" + $Name + ".log")
    }
}

Require-Path -PathText $TracksCsv -Label "tracks csv"
Require-Path -PathText $MaskDir -Label "mask dir"
Require-Path -PathText ("highway_anomaly\checkpoints\" + $ModelName) -Label "checkpoint"
Require-Path -PathText ("highway_anomaly\checkpoints\" + $ScalerName) -Label "scaler"

$runs = @(
    @{
        Name = "reconpred_component_prediction_only"
        ReconWeight = 0.0
        PredWeight = 1.0
        OutputCsv = "outputs/fusion_dataset_scores_recon_pred_prediction_only.csv"
    },
    @{
        Name = "reconpred_component_reconstruction_only"
        ReconWeight = 1.0
        PredWeight = 0.0
        OutputCsv = "outputs/fusion_dataset_scores_recon_pred_reconstruction_only.csv"
    },
    @{
        Name = "reconpred_component_reconstruction_prediction"
        ReconWeight = 0.4
        PredWeight = 0.6
        OutputCsv = "outputs/fusion_dataset_scores_recon_pred_reconstruction_prediction.csv"
    }
)

$summary = foreach ($run in $runs) {
    Invoke-AblationRun `
        -Name $run.Name `
        -ReconWeight $run.ReconWeight `
        -PredWeight $run.PredWeight `
        -OutputCsv $run.OutputCsv
}

$summary | Export-Csv -Path $summaryPath -NoTypeInformation -Encoding utf8
$summary | Format-Table -AutoSize
Write-Host ("Saved summary to: " + $summaryPath)
