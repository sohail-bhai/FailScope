@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Training Dependency Installer
echo ============================================
echo.
echo Project root:
cd
echo.

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
    set "PIP=venv\Scripts\python.exe -m pip"
    echo Using project venv Python:
    venv\Scripts\python.exe --version
) else (
    set "PY=python"
    set "PIP=python -m pip"
    echo WARNING: venv\Scripts\python.exe not found.
    echo Using system Python instead:
    python --version
)

echo.
echo Checking Python path...
%PY% -c "import sys; print(sys.executable)"

echo.
echo Upgrading pip...
%PIP% install --upgrade pip

echo.
echo Installing PyTorch CPU packages...
%PIP% install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

if errorlevel 1 (
    echo.
    echo ERROR: PyTorch installation failed.
    echo If install fails on Python 3.13/3.14, create a Python 3.12 venv and retry.
    echo Recommended:
    echo   py -3.12 -m venv venv
    echo   venv\Scripts\activate
    echo   python -m pip install --upgrade pip
    pause
    exit /b 1
)

echo.
echo Installing YOLO training packages...
%PIP% install ultralytics opencv-python numpy pyyaml pandas streamlit

if errorlevel 1 (
    echo.
    echo ERROR: YOLO dependency installation failed.
    pause
    exit /b 1
)

echo.
echo Running import check...
%PY% -c "import torch; import ultralytics; import cv2; import numpy; import yaml; import pandas; import streamlit; print('Dependency check passed. Torch:', torch.__version__)"

if errorlevel 1 (
    echo.
    echo ERROR: Import check failed even after installation.
    pause
    exit /b 1
)

echo.
echo ============================================
echo Dependencies installed successfully.
echo Next options:
echo   Main demo:      bat\run_failscope_main.bat
echo   Weak dataset:   bat\01_prepare_USABLE_weak_dataset.bat
echo   Medium dataset: bat\01_prepare_MEDIUM_dataset.bat
echo ============================================
pause
