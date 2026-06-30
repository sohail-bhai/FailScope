@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Train MEDIUM Model
echo ============================================
echo.
echo This trains a medium model from yolov8n.pt.
echo It should be better than weak, but below strong.
echo.

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

%PY% -c "import torch; import ultralytics; print('Dependencies OK')"

if errorlevel 1 (
    echo.
    echo ERROR: Required dependencies are missing.
    echo Run: bat\00_install_training_dependencies.bat
    pause
    exit /b 1
)

if not exist "datasets\person_medium\data.yaml" (
    echo.
    echo ERROR: datasets\person_medium\data.yaml not found.
    echo Run: bat\01_prepare_MEDIUM_dataset.bat
    pause
    exit /b 1
)

%PY% scripts\04_train_yolo_model.py ^
  --model yolov8n.pt ^
  --data datasets\person_medium\data.yaml ^
  --epochs 15 ^
  --imgsz 512 ^
  --batch 4 ^
  --patience 4 ^
  --device cpu ^
  --project runs\detect ^
  --name failscope_medium_person ^
  --exist-ok

if errorlevel 1 (
    echo.
    echo Medium model training failed.
    pause
    exit /b 1
)

pause
