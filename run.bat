@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)
.venv\Scripts\python.exe -c "import cv2, fastapi, ultralytics, onnxruntime" 2>nul
if errorlevel 1 (
    .venv\Scripts\pip.exe install -r requirements.txt
)
.venv\Scripts\python.exe app.py
pause
