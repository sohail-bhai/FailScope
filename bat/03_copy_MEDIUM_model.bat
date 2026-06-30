@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Copy MEDIUM Model
echo ============================================

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

%PY% scripts\03_copy_trained_model.py ^
  --source runs\detect\failscope_medium_person\weights\best.pt ^
  --target models\medium\medium_model.pt

if errorlevel 1 (
    echo.
    echo Copy failed.
    echo Expected source:
    echo runs\detect\failscope_medium_person\weights\best.pt
    pause
    exit /b 1
)

echo.
echo Medium model ready:
echo models\medium\medium_model.pt
echo.
echo Now run FailScope and select: Medium Model

pause
