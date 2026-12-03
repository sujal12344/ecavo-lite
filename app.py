"""Single-process FastAPI server for Ecavo Lite (1 Camera: PPE Kit + Face Recognition)."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional


def _ensure_venv_and_deps() -> None:
    """Auto-creates/repairs .venv, installs missing requirements, and re-launches inside .venv if run with global python."""
    if os.getenv("ECAVO_SKIP_VENV") == "1" or os.getenv("ECAVO_NO_AUTOSTART") == "1":
        return

    base_dir = Path(__file__).resolve().parent
    venv_dir = base_dir / ".venv"
    is_win = os.name == "nt"
    venv_py = venv_dir / ("Scripts/python.exe" if is_win else "bin/python")
    venv_pip = venv_dir / ("Scripts/pip.exe" if is_win else "bin/pip")
    req_file = base_dir / "requirements.txt"

    in_venv = (sys.prefix != sys.base_prefix)
    if not in_venv:
        if venv_dir.exists() and (not venv_py.exists() or not venv_pip.exists()):
            print("[Ecavo Lite] Cleaning broken .venv...")
            shutil.rmtree(venv_dir, ignore_errors=True)
        if not venv_py.exists():
            print("[Ecavo Lite] Creating .venv...")
            subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])

        check_cmd = "import cv2, fastapi, uvicorn, ultralytics, onnxruntime, numpy, pydantic, lap"
        if subprocess.call([str(venv_py), "-c", check_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
            print("[Ecavo Lite] Installing missing packages from requirements.txt...")
            subprocess.check_call([str(venv_pip), "install", "-r", str(req_file)])

        if Path(sys.argv[0]).resolve() == Path(__file__).resolve():
            rc = subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])
            sys.exit(rc)
    else:
        required = ("cv2", "fastapi", "uvicorn", "ultralytics", "onnxruntime", "numpy", "pydantic", "lap")
        if any(importlib.util.find_spec(m) is None for m in required):
            print("[Ecavo Lite] Installing missing packages into .venv...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req_file)])


_ensure_venv_and_deps()


def _ensure_windows_torch_runtime() -> None:
    """Ensures torch DLLs and Microsoft VC++ Redistributable (x64) load cleanly on Windows without looping."""
    if os.name != "nt" or os.getenv("ECAVO_NO_AUTOSTART") == "1":
        return

    # Ensure torch\lib is on Windows DLL search path before importing torch
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.is_dir():
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(torch_lib))
            except Exception:
                pass
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")

    try:
        import torch  # noqa: F401
        return
    except OSError as exc:
        if "shm.dll" not in str(exc) and "126" not in str(exc):
            raise

        env = os.environ.copy()
        if env.get("ECAVO_VCREDIST_DONE") != "1":
            import tempfile
            import urllib.request

            print("[Ecavo Lite] Missing Windows VC++ runtime for PyTorch (shm.dll). Downloading & installing...")
            installer_path = Path(tempfile.gettempdir()) / "vc_redist.x64.exe"
            urllib.request.urlretrieve("https://aka.ms/vs/17/release/vc_redist.x64.exe", str(installer_path))
            rc = subprocess.call([str(installer_path), "/install", "/passive", "/norestart"])
            if rc not in (0, 1638, 3010):
                raise RuntimeError(f"VC++ Redistributable installer exited with code {rc}")
            env["ECAVO_VCREDIST_DONE"] = "1"
            print("[Ecavo Lite] VC++ runtime checked. Restarting in a fresh process...")
            sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))

        # If VC++ was already installed/checked and torch still fails on shm.dll,
        # install stable torch==2.5.1 + torchvision==0.20.1 on Python < 3.14 once.
        if sys.version_info < (3, 14) and env.get("ECAVO_TORCH_PINNED") != "1":
            print("[Ecavo Lite] Switching to stable PyTorch 2.5.1 for Windows compatibility...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "torch==2.5.1", "torchvision==0.20.1"])
            env["ECAVO_TORCH_PINNED"] = "1"
            sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))

        raise RuntimeError(
            "PyTorch failed to load shm.dll even after installing VC++ Redistributable. "
            "Please reboot Windows once so the VC++ runtime finishes registering, then run run.bat again."
        ) from exc


_ensure_windows_torch_runtime()

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import db
from config import ALL_PPE_CLASSES, BASE_DIR, SITE_PRESETS, SNAPSHOT_DIR, build_rtsp_url, load_config, save_config
from engines import SingleCameraWorker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ecavo_lite")

worker: Optional[SingleCameraWorker] = None


def _get_worker() -> SingleCameraWorker:
    if worker is None:
        raise HTTPException(status_code=503, detail="AI worker not initialized")
    return worker


def _masked_rtsp_display(cfg: dict) -> str:
    url = build_rtsp_url(cfg)
    if "@" in url and "://" in url:
        proto, rest = url.split("://", 1)
        creds, host = rest.split("@", 1)
        if ":" in creds:
            user = creds.split(":", 1)[0]
            return f"{proto}://{user}:***@{host}"
    return url


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global worker
    db.init_db()
    if os.getenv("ECAVO_NO_AUTOSTART") != "1":
        cfg = load_config()
        worker = SingleCameraWorker(cfg)
        worker.start()
        logger.info(f"Ecavo Lite started for camera {cfg.get('camera_ip')} ({_masked_rtsp_display(cfg)})")
    try:
        yield
    finally:
        if worker is not None:
            worker.stop()


app = FastAPI(title="Ecavo Lite - PPE & Face AI", version="1.0.0", lifespan=lifespan)

SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_DIR)), name="snapshots")


class ConfigUpdate(BaseModel):
    camera_name: Optional[str] = None
    camera_ip: Optional[str] = None
    rtsp_port: Optional[int] = None
    rtsp_username: Optional[str] = None
    rtsp_password: Optional[str] = None
    rtsp_path: Optional[str] = None
    rtsp_url_override: Optional[str] = None
    ppe_enabled: Optional[bool] = None
    face_enabled: Optional[bool] = None
    required_ppe_items: Optional[List[str]] = None
    ai_fps: Optional[float] = None


@app.get("/")
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI missing")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    w = worker
    return {
        "status": "ok",
        "camera_status": w.status if w else "stopped",
        "last_error": getattr(w, "last_error", "") if w else "",
        "read_fps": w.read_fps if w else 0.0,
        "ai_fps": w.ai_fps if w else 0.0,
        "device": w.device if w else "cpu",
        "enrolled_count": len(db.list_enrolled_faces()),
        "active_boxes": len(w.cached_boxes) if w else 0,
    }


@app.get("/api/config")
def get_config():
    cfg = load_config()
    return {
        **cfg,
        "rtsp_password": "******" if cfg.get("rtsp_password") else "",
        "rtsp_url_display": _masked_rtsp_display(cfg),
        "all_ppe_classes": ALL_PPE_CLASSES,
        "presets": {
            k: {"label": v["label"], "camera_ip": v["camera_ip"], "wifi_ssid": v["wifi_ssid"]}
            for k, v in SITE_PRESETS.items()
        },
    }


@app.post("/api/site/{site_key}")
def switch_site(site_key: str):
    preset = SITE_PRESETS.get(site_key)
    if not preset:
        raise HTTPException(status_code=404, detail="Unknown site preset")
    cur = load_config()
    for field in ("camera_name", "camera_ip", "rtsp_port", "rtsp_username", "rtsp_password", "rtsp_path", "rtsp_url_override"):
        cur[field] = preset[field]
    cur["active_site"] = site_key
    saved = save_config(cur)
    if worker is not None:
        worker.last_error = ""
        worker.update_config(saved)

    wifi_ssid = preset.get("wifi_ssid", "")
    wifi_status = "Wi-Fi switch skipped"
    if wifi_ssid and sys.platform == "win32" and os.getenv("ECAVO_NO_AUTOSTART") != "1":
        try:
            res = subprocess.run(
                ["netsh", "wlan", "connect", f"name={wifi_ssid}"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            out = (res.stdout or res.stderr or "").strip()
            wifi_status = out if out else f"Requested Wi-Fi: {wifi_ssid}"
        except Exception as exc:
            wifi_status = f"Wi-Fi switch unavailable: {exc}"

    return {
        "active_site": site_key,
        "label": preset["label"],
        "camera_ip": saved["camera_ip"],
        "wifi_ssid": wifi_ssid,
        "wifi_status": wifi_status,
        "rtsp_url_display": _masked_rtsp_display(saved),
    }


@app.post("/api/config")
def update_config(payload: ConfigUpdate):
    cur = load_config()
    updates = payload.model_dump(exclude_unset=True)
    # Do not overwrite stored password with masked placeholder
    if updates.get("rtsp_password") == "******":
        updates.pop("rtsp_password", None)
    if "required_ppe_items" in updates and updates["required_ppe_items"] is not None:
        updates["required_ppe_items"] = [i for i in updates["required_ppe_items"] if i in ALL_PPE_CLASSES]
    cur.update(updates)
    saved = save_config(cur)
    if worker is not None:
        worker.update_config(saved)
    return {
        **saved,
        "rtsp_password": "******" if saved.get("rtsp_password") else "",
        "rtsp_url_display": _masked_rtsp_display(saved),
    }


@app.get("/api/stream/mjpeg")
async def stream_mjpeg():
    w = _get_worker()

    async def gen():
        last_bytes = None
        while True:
            jpg = w.latest_jpeg
            if jpg and jpg is not last_bytes:
                last_bytes = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.06)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream/snapshot")
def stream_snapshot():
    w = _get_worker()
    if not w.latest_jpeg:
        raise HTTPException(status_code=503, detail="No frame available yet")
    return Response(content=w.latest_jpeg, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Face Recognition & Enrollment
# ---------------------------------------------------------------------------
@app.get("/api/faces")
def get_faces():
    return db.list_enrolled_faces(include_embeddings=False)


@app.post("/api/faces/enroll")
async def enroll_face(
    name: str = Form(...),
    role: str = Form("employee"),
    department: str = Form(""),
    use_live_frame: bool = Form(False),
    photo: Optional[UploadFile] = File(None),
):
    w = _get_worker()
    img: Optional[np.ndarray] = None
    if use_live_frame:
        with w._frame_lock:
            img = None if w.latest_frame is None else w.latest_frame.copy()
        if img is None:
            raise HTTPException(status_code=400, detail="Camera has no live frame yet")
    elif photo is not None:
        raw = await photo.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="Provide a photo file or set use_live_frame=true")

    if img is None or img.size == 0:
        raise HTTPException(status_code=400, detail="Invalid image")

    extracted = w.face_engine.extract_embedding_from_image(img)
    if extracted is None:
        raise HTTPException(status_code=422, detail="No clear face detected in the image")
    embedding, crop = extracted
    rec = db.add_enrolled_face(name=name, role=role, department=department, embedding=embedding, thumbnail_frame=crop)
    w.reload_gallery()
    return rec


@app.delete("/api/faces/{face_id}")
def remove_face(face_id: str):
    if not db.delete_enrolled_face(face_id):
        raise HTTPException(status_code=404, detail="Face not found")
    if worker is not None:
        worker.reload_gallery()
    return {"deleted": face_id}


@app.get("/api/faces/events")
def get_face_events(limit: int = Query(100, ge=1, le=500)):
    return db.list_face_events(limit=limit)


# ---------------------------------------------------------------------------
# Alerts (PPE Violations + Unauthorized Persons + Blacklist)
# ---------------------------------------------------------------------------
@app.get("/api/alerts")
def get_alerts(alert_type: Optional[str] = Query(None), limit: int = Query(100, ge=1, le=500)):
    return db.list_alerts(alert_type=alert_type, limit=limit)


@app.post("/api/alerts/{alert_id}/ack")
def ack_alert(alert_id: str):
    if not db.acknowledge_alert(alert_id):
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"acknowledged": alert_id}


@app.delete("/api/alerts/flush")
def flush_all_alerts():
    deleted = db.flush_alerts()
    return {"deleted_count": deleted}


@app.delete("/api/alerts/{alert_id}")
def delete_single_alert(alert_id: str):
    if not db.delete_alert(alert_id):
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"deleted": alert_id}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
