@echo off
cd /d "%~dp0"
where git >nul 2>nul
if %errorlevel%==0 (
    echo [Ecavo Lite] Checking for updates...
    git pull --ff-only || (
        echo [Ecavo Lite] Syncing with origin/main...
        git fetch origin main
        git reset --hard origin/main
    )
)
if not exist ".venv\Scripts\python.exe" (
    if exist ".venv" rmdir /s /q ".venv"
    echo [Ecavo Lite] Creating fresh .venv...
    python -m venv .venv
)
if not exist ".venv\Scripts\pip.exe" (
    rmdir /s /q ".venv"
    echo [Ecavo Lite] Recreating corrupted .venv...
    python -m venv .venv
)
.venv\Scripts\python.exe -c "import cv2, fastapi, uvicorn, ultralytics, onnxruntime, numpy, pydantic, lap" 2>nul
if errorlevel 1 (
    echo [Ecavo Lite] Installing missing requirements...
    .venv\Scripts\pip.exe install -r requirements.txt
)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do taskkill /F /PID %%a >nul 2>nul
.venv\Scripts\python.exe app.py
pause
