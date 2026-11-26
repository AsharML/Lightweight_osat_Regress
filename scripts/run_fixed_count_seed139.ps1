# Fixed-count Direct and Exemplar runs (unified trainer), seed 139,
# Balloon Resection, Peg Transfer, Suture & Knot.
# Results: D:\Ashar\Majep\LASANA\FixedCount_UnifiedTrainer\{direct,exemplar}\...
# Re-running this script resumes from each run's last checkpoint.

$Python = 'C:\Users\labuser\.conda\envs\torch_n\python.exe'
$Repo = Split-Path -Parent $PSScriptRoot
$LasanaRoot = 'D:\Ashar\Majep\LASANA'
$OutputRoot = Join-Path $LasanaRoot 'FixedCount_UnifiedTrainer'
$CacheRoot = Join-Path $LasanaRoot 'FrameGridCache_FixedCountResampled'
$Tasks = @('BalloonResection', 'PegTransfer', 'SutureAndKnot')

New-Item -ItemType Directory -Force $OutputRoot | Out-Null
$env:PYTHONIOENCODING = 'utf-8'

foreach ($Preset in @('direct', 'exemplar')) {
    Write-Host "=== Fixed-count $Preset | seed 139 ===" -ForegroundColor Cyan
    & $Python -u (Join-Path $Repo 'scripts\run_fixed_count.py') `
        --preset $Preset `
        --lasana-root $LasanaRoot `
        --output-root $OutputRoot `
        --frame-cache-root $CacheRoot `
        --tasks $Tasks `
        --seeds 139 2>&1 | Tee-Object -FilePath (Join-Path $OutputRoot "log_$Preset.txt") -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fixed-count $Preset failed (exit $LASTEXITCODE); see log_$Preset.txt" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}
Write-Host 'All fixed-count runs finished.' -ForegroundColor Green
