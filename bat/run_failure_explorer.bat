@echo off
setlocal
cd /d "%~dp0.."

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

%PY% -m streamlit run app_failure_explorer.py

pause
