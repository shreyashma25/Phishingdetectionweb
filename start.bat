@echo off
:: ─────────────────────────────────────────────
::  AI Shield — One-Click Start (Windows)
::  Double-click this file to run
:: ─────────────────────────────────────────────

echo.
echo ╔══════════════════════════════════════╗
echo ║      AI SHIELD — STARTUP SCRIPT     ║
echo ╚══════════════════════════════════════╝
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo X Python not found. Download from https://python.org
    pause
    exit /b 1
)
echo + Python found

:: Install dependencies
echo.
echo - Installing dependencies...
pip install -r requirements.txt -q
echo + Dependencies installed

:: Train model if not present
if not exist "models\phishing_model.pkl" (
    echo.
    echo - Training phishing model for the first time...
    python train.py
) else (
    echo + Model already trained - skipping
)

:: Open frontend
echo.
echo - Opening frontend in browser...
start frontend\index.html

:: Start backend
echo.
echo - Starting backend at http://localhost:8000
echo   API docs: http://localhost:8000/docs
echo   Press Ctrl+C to stop
echo.
python run.py

pause
