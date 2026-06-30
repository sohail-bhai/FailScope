@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Augmentation Lab
echo ============================================
echo.

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
    echo WARNING: venv\Scripts\python.exe not found. Using system Python.
)

%PY% -m streamlit run app_augmentation_lab.py

pause
