@echo off
cd /d "%~dp0"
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
.venv\Scripts\python.exe app.py
pause
