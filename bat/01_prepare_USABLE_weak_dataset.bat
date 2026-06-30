@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Prepare USABLE Weak Dataset
echo ============================================
echo.
echo This creates a weak-but-detecting dataset.
echo Default input video path: train\Weak_train.mp4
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
%PY% -c "import torch; import ultralytics; import cv2; print('Dependencies OK')"

if errorlevel 1 (
    echo.
    echo ERROR: Required dependencies are missing.
    echo Run: bat\00_install_training_dependencies.bat
    pause
    exit /b 1
)

if not exist "train\Weak_train.mp4" (
    echo.
    echo ERROR: train\Weak_train.mp4 not found.
    echo Put your weak training video at train\Weak_train.mp4 or edit this BAT file.
    pause
    exit /b 1
)

%PY% scripts\01_make_person_dataset_from_video.py ^
  --video "train\Weak_train.mp4" ^
  --output datasets\person_weak ^
  --max-frames 80 ^
  --frame-step 5 ^
  --model yolov8n.pt ^
  --conf 0.25 ^
  --degrade none

if errorlevel 1 (
  echo.
  echo Dataset preparation failed.
  echo Use a clearer video, lower --conf to 0.15, or check the video path.
  pause
  exit /b 1
)

%PY% scripts\02_count_dataset.py --dataset datasets\person_weak

pause
