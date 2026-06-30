@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Prepare MEDIUM Dataset
echo ============================================
echo.
echo Put your 3 training videos here:
echo datasets\medium_source_videos\
echo.
echo Recommended:
echo - 3 videos
echo - 15 seconds each
echo - visible person/object
echo - do NOT use the final test video
echo.

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

%PY% -c "import torch; import ultralytics; import cv2; print('Dependencies OK')"

if errorlevel 1 (
    echo.
    echo ERROR: Required dependencies are missing.
    echo Run: bat\00_install_training_dependencies.bat
    pause
    exit /b 1
)

%PY% scripts\08_make_medium_dataset_from_video_folder.py ^
  --videos-folder datasets\medium_source_videos ^
  --output datasets\person_medium ^
  --max-frames-per-video 80 ^
  --frame-step 4 ^
  --model yolov8n.pt ^
  --conf 0.25 ^
  --split 0.85

if errorlevel 1 (
    echo.
    echo Medium dataset preparation failed.
    echo If too few frames are labeled, lower --conf to 0.15 or use clearer videos.
    pause
    exit /b 1
)

%PY% scripts\02_count_dataset.py --dataset datasets\person_medium

pause
