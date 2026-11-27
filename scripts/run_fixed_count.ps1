# Fixed-count GRS runs (Paper 2, Sections 2.3.2 and 2.6.2) through the unified trainer.
# Runs the Direct preset, then the Exemplar preset, for each task and seed given.
#
# Default: Peg Transfer, all three paper seeds (139, 358, 605). The dataset
# folder comes from -LasanaRoot or the LASANA_ROOT environment variable; the
# interpreter from -Python or LASANA_PYTHON (default: python on PATH).
#   powershell -ExecutionPolicy Bypass -File scripts\run_fixed_count.ps1 -LasanaRoot <LASANA folder>
# Other selections:
#   ... -Tasks BalloonResection,SutureAndKnot -Seeds 139
#   ... -Presets exemplar
#
# Results: <OutputRoot>\{direct,exemplar}\<run name>\ ; logs: <OutputRoot>\log_<preset>.txt (UTF-16).
# Re-running with the same arguments resumes each run from its last checkpoint (--run-mode auto).
# Runs one at a time on the GPU; do not start a second copy while one is training.

param(
    [string[]]$Tasks = @('PegTransfer'),
    [int[]]$Seeds = @(139, 358, 605),
    [ValidateSet('direct', 'exemplar')]
    [string[]]$Presets = @('direct', 'exemplar'),
    [string]$Python = $(if ($env:LASANA_PYTHON) { $env:LASANA_PYTHON } else { 'python' }),
    [string]$LasanaRoot = $env:LASANA_ROOT,
    [string]$OutputRoot = '',
    [string]$CacheRoot = ''
)

if (-not $LasanaRoot) {
    Write-Host 'Set -LasanaRoot or the LASANA_ROOT environment variable to the LASANA dataset folder.' -ForegroundColor Red
    exit 2
}
$Repo = Split-Path -Parent $PSScriptRoot
if (-not $OutputRoot) { $OutputRoot = Join-Path $LasanaRoot 'FixedCount_UnifiedTrainer' }
if (-not $CacheRoot) { $CacheRoot = Join-Path $LasanaRoot 'FrameGridCache_FixedCountResampled' }

New-Item -ItemType Directory -Force $OutputRoot | Out-Null
$env:PYTHONIOENCODING = 'utf-8'

foreach ($Preset in $Presets) {
    Write-Host "=== Fixed-count $Preset | tasks $($Tasks -join ', ') | seeds $($Seeds -join ', ') ===" -ForegroundColor Cyan
    & $Python -u (Join-Path $Repo 'scripts\run_fixed_count.py') `
        --preset $Preset `
        --lasana-root $LasanaRoot `
        --output-root $OutputRoot `
        --frame-cache-root $CacheRoot `
        --tasks $Tasks `
        --seeds $Seeds 2>&1 | Tee-Object -FilePath (Join-Path $OutputRoot "log_$Preset.txt") -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fixed-count $Preset failed (exit $LASTEXITCODE); see log_$Preset.txt" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}
Write-Host 'All fixed-count runs finished.' -ForegroundColor Green
