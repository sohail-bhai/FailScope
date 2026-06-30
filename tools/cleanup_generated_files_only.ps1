# FailScope CV safe cleanup script
# Removes generated outputs/caches only. It does NOT remove source code, models, datasets, or venv.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "FailScope CV - Safe Generated Files Cleanup" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "Project root: $ProjectRoot"
Write-Host ""
Write-Host "This will remove generated outputs and caches only." -ForegroundColor Yellow
Write-Host "It will NOT remove: models, datasets, src, app files, scripts, bat files, or venv." -ForegroundColor Green
Write-Host ""

$Targets = @(
    "src\__pycache__",
    "outputs\baseline_frames",
    "outputs\stressed_frames",
    "outputs\failures",
    "outputs\reports",
    "outputs\model_benchmark",
    "outputs\demo_report",
    "outputs\augmentation_lab",
    "outputs\evidence_pack",
    "runs\detect\failscope_medium_person"
)

$CacheFiles = @(
    "datasets\person_weak\labels\*.cache",
    "datasets\person_medium\labels\*.cache"
)

Write-Host "Cleanup targets:" -ForegroundColor Cyan
foreach ($Target in $Targets) {
    if (Test-Path $Target) {
        Write-Host "  FOUND  $Target" -ForegroundColor Yellow
    } else {
        Write-Host "  SKIP   $Target"
    }
}
foreach ($Pattern in $CacheFiles) {
    $Matches = Get-ChildItem -Path $Pattern -ErrorAction SilentlyContinue
    if ($Matches.Count -gt 0) {
        Write-Host "  FOUND  $Pattern" -ForegroundColor Yellow
    } else {
        Write-Host "  SKIP   $Pattern"
    }
}

Write-Host ""
$Confirm = Read-Host "Type YES to delete these generated files"
if ($Confirm -ne "YES") {
    Write-Host "Cleanup cancelled." -ForegroundColor Yellow
    exit 0
}

foreach ($Target in $Targets) {
    if (Test-Path $Target) {
        Remove-Item $Target -Recurse -Force
        Write-Host "Deleted: $Target" -ForegroundColor Green
    }
}

foreach ($Pattern in $CacheFiles) {
    Get-ChildItem -Path $Pattern -ErrorAction SilentlyContinue | ForEach-Object {
        Remove-Item $_.FullName -Force
        Write-Host "Deleted: $($_.FullName)" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "Cleanup complete." -ForegroundColor Green
Write-Host "Note: Presentation/Evidence pages may be empty until Benchmark is run again." -ForegroundColor Yellow
