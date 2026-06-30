@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Check MEDIUM Setup
echo ============================================

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Videos in datasets\medium_source_videos:
dir datasets\medium_source_videos

echo.
echo Dataset count:
if exist "datasets\person_medium\data.yaml" (
    %PY% scripts\02_count_dataset.py --dataset datasets\person_medium
) else (
    echo datasets\person_medium\data.yaml not found yet.
)

echo.
echo Model:
if exist "models\medium\medium_model.pt" (
    echo models\medium\medium_model.pt exists.
) else (
    echo models\medium\medium_model.pt not found yet.
)

pause
