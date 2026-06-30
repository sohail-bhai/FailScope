@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Train USABLE Weak Model
echo ============================================
echo.
echo This trains a weak-but-detecting model.
echo It uses pretrained yolov8n.pt, few frames, few epochs.
echo.

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Using Python:
%PY% -c "import sys; print(sys.executable)"
echo.

echo Checking dependencies...
%PY% -c "import torch; import ultralytics; print('Dependencies OK')"

if errorlevel 1 (
    echo.
    echo ERROR: Required dependencies are missing.
    echo Run: bat\00_install_training_dependencies.bat
    pause
    exit /b 1
)

if not exist "datasets\person_weak\data.yaml" (
    echo.
    echo ERROR: datasets\person_weak\data.yaml not found.
    echo Run: bat\01_prepare_USABLE_weak_dataset.bat
    pause
    exit /b 1
)

%PY% scripts\04_train_yolo_model.py ^
  --model yolov8n.pt ^
  --data datasets\person_weak\data.yaml ^
  --epochs 6 ^
  --imgsz 416 ^
  --batch 4 ^
  --patience 2 ^
  --device cpu ^
  --project runs\detect ^
  --name failscope_usable_weak_person ^
  --exist-ok

if errorlevel 1 (
  echo.
  echo Usable weak model training failed.
  pause
  exit /b 1
)

pause
