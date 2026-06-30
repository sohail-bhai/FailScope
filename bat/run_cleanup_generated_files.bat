@echo off
setlocal
cd /d "%~dp0.."

echo ============================================
echo FailScope CV - Safe Cleanup
echo ============================================
echo.

powershell -ExecutionPolicy Bypass -File ".\tools\cleanup_generated_files_only.ps1"

pause
