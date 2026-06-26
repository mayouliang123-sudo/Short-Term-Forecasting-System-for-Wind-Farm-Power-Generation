@echo off
cd /d "%~dp0"

:: Check for embedded Python first, fall back to system Python
if exist "python\python.exe" (
    set PYTHON_EXE=python\python.exe
) else (
    set PYTHON_EXE=python
)

echo ============================================================
echo    Wind Power Prediction System - Starting...
echo ============================================================

"%PYTHON_EXE%" launcher.py

if errorlevel 1 (
    echo.
    echo Program exited with an error.
    pause
)
