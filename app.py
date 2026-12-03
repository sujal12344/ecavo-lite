"""Single-process FastAPI server for Ecavo Lite (1 Camera: PPE Kit + Face Recognition)."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional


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
workers: Dict[str, SingleCameraWorker] = {}


def _get_worker(camera_id: Optional[str] = None) -> SingleCameraWorker:
    if camera_id and camera_id in workers:
        return workers[camera_id]
    if worker is not None:
        return worker
    if workers:
        return next(iter(workers.values()))
    raise HTTPException(status_code=503, detail="AI worker not initialized")


def _merged_cam_cfg(global_cfg: dict, cam: dict) -> dict:
    merged = dict(global_cfg)
    merged.update(cam)
    return merged


def _sync_workers(cfg: dict) -> None:
    global worker
    if os.getenv("ECAVO_NO_AUTOSTART") == "1":
        return
    cams = cfg.get("cameras") or []
    wanted_ids = [str(c.get("camera_id") or f"CAM-{i+1:02d}") for i, c in enumerate(cams)]

    # Stop removed cameras
    for cid in list(workers.keys()):
        if cid not in wanted_ids:
            workers.pop(cid).stop()

    # Start or update active cameras
    for i, cam in enumerate(cams):
        cid = wanted_ids[i]
        cam["camera_id"] = cid
        merged = _merged_cam_cfg(cfg, cam)
        if cid in workers:
            workers[cid].update_config(merged)
        else:
            w = SingleCameraWorker(merged)
            w.start()
            workers[cid] = w
            logger.info(f"Started camera {cid} ({_masked_rtsp_display(merged)})")

    worker = workers.get(wanted_ids[0]) if wanted_ids else (next(iter(workers.values())) if workers else None)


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
    db.init_db()
    if os.getenv("ECAVO_NO_AUTOSTART") != "1":
        cfg = load_config()
        _sync_workers(cfg)
    try:
        yield
    finally:
        for w in list(workers.values()):
            w.stop()
        workers.clear()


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


class CameraCreate(BaseModel):
    camera_name: Optional[str] = None
    camera_ip: Optional[str] = None
    rtsp_port: int = 554
    rtsp_username: Optional[str] = None
    rtsp_password: Optional[str] = None
    rtsp_path: Optional[str] = None
    rtsp_url_override: str = ""
    channels: Optional[List[int]] = None
    channel_items: Optional[List[Dict[str, Any]]] = None


@app.get("/")
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI missing")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health(camera_id: Optional[str] = None):
    w = workers.get(camera_id) if camera_id else (worker or (next(iter(workers.values())) if workers else None))
    cfg = load_config()
    cam_list = []
    for c in cfg.get("cameras") or []:
        cid = str(c.get("camera_id") or "")
        cw = workers.get(cid)
        cam_list.append({
            "camera_id": cid,
            "camera_name": c.get("camera_name") or cid,
            "camera_ip": c.get("camera_ip") or "",
            "rtsp_path": c.get("rtsp_path") or "",
            "camera_status": cw.status if cw else "stopped",
            "last_error": getattr(cw, "last_error", "") if cw else "",
            "auth_note": getattr(cw, "auth_note", "") if cw else "",
            "read_fps": cw.read_fps if cw else 0.0,
            "ai_fps": cw.ai_fps if cw else 0.0,
            "active_boxes": len(cw.cached_boxes) if cw else 0,
        })
    return {
        "status": "ok",
        "camera_status": w.status if w else "stopped",
        "last_error": getattr(w, "last_error", "") if w else "",
        "auth_note": getattr(w, "auth_note", "") if w else "",
        "read_fps": w.read_fps if w else 0.0,
        "ai_fps": w.ai_fps if w else 0.0,
        "device": w.device if w else "cpu",
        "enrolled_count": len(db.list_enrolled_faces()),
        "active_boxes": len(w.cached_boxes) if w else 0,
        "cameras": cam_list,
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


def _save_site_cameras(cur: dict) -> None:
    site = cur.get("active_site")
    if site:
        site_cams = dict(cur.get("site_cameras") or {})
        site_cams[site] = list(cur.get("cameras") or [])
        cur["site_cameras"] = site_cams


@app.post("/api/site/{site_key}")
def switch_site(site_key: str):
    preset = SITE_PRESETS.get(site_key)
    if not preset:
        raise HTTPException(status_code=404, detail="Unknown site preset")
    cur = load_config()
    old_site = cur.get("active_site")
    site_cams = dict(cur.get("site_cameras") or {})
    if old_site and old_site != site_key and cur.get("cameras"):
        site_cams[old_site] = cur["cameras"]

    for field in ("camera_name", "camera_ip", "rtsp_port", "rtsp_username", "rtsp_password", "rtsp_path", "rtsp_url_override"):
        cur[field] = preset[field]
    cur["active_site"] = site_key

    restored = site_cams.get(site_key)
    other_ips = {v["camera_ip"] for k, v in SITE_PRESETS.items() if k != site_key}
    if isinstance(restored, list) and restored:
        restored = [c for c in restored if c.get("camera_ip") not in other_ips]
    if isinstance(restored, list) and restored:
        cur["cameras"] = restored
    else:
        cur["cameras"] = [
            {
                "camera_id": "CAM-01",
                "camera_name": preset["camera_name"],
                "camera_ip": preset["camera_ip"],
                "rtsp_port": preset["rtsp_port"],
                "rtsp_username": preset["rtsp_username"],
                "rtsp_password": preset["rtsp_password"],
                "rtsp_path": preset["rtsp_path"],
                "rtsp_url_override": preset["rtsp_url_override"],
            }
        ]
    site_cams[site_key] = cur["cameras"]
    cur["site_cameras"] = site_cams
    saved = save_config(cur)
    for w in workers.values():
        w.last_error = ""
    _sync_workers(saved)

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
    if cur.get("camera_ip") == "10.20.10.74":
        cur["active_site"] = "apml_goregaon"
    elif cur.get("camera_ip") == "192.168.2.201":
        cur["active_site"] = "prayagraj_hikvision"
    elif cur.get("camera_ip") in ("192.168.2.200", "192.168.10.252", "192.168.2.34"):
        cur["active_site"] = "prayagraj_office"
    if cur.get("cameras"):
        for field in ("camera_name", "camera_ip", "rtsp_port", "rtsp_username", "rtsp_password", "rtsp_path", "rtsp_url_override"):
            if field in updates:
                cur["cameras"][0][field] = cur[field]
        if "camera_ip" in updates and "camera_name" not in updates:
            cur["cameras"][0]["camera_name"] = f"Camera ({cur['camera_ip']})"
    site_cams = dict(cur.get("site_cameras") or {})
    if cur.get("active_site"):
        site_cams[cur["active_site"]] = cur.get("cameras") or []
    cur["site_cameras"] = site_cams
    saved = save_config(cur)
    _sync_workers(saved)
    return {
        **saved,
        "rtsp_password": "******" if saved.get("rtsp_password") else "",
        "rtsp_url_display": _masked_rtsp_display(saved),
    }


@app.get("/api/network/scan")
def scan_network_for_rtsp():
    """Fast parallel TCP port 554 scan on the active /24 subnet to find NVR/camera IPs."""
    local_ip = ""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        try:
            local_ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            local_ip = ""

    if not local_ip or "." not in local_ip or local_ip.startswith("127."):
        return {"local_ip": local_ip, "subnet": "", "rtsp_hosts": []}

    prefix = ".".join(local_ip.split(".")[:3])
    candidates = [f"{prefix}.{i}" for i in range(1, 255)]

    def _check(ip: str) -> Optional[str]:
        try:
            with socket.create_connection((ip, 554), timeout=0.45):
                return ip
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=64) as pool:
        found = [ip for ip in pool.map(_check, candidates) if ip]

    return {"local_ip": local_ip, "subnet": f"{prefix}.0/24", "rtsp_hosts": sorted(found)}


@app.get("/api/nvr/discover")
def discover_nvr_channels(
    ip: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
):
    """Dynamically fetch all camera channels & names from a CP Plus / Dahua or Hikvision NVR."""
    import httpx

    cur = load_config()
    target_ip = (ip or cur.get("camera_ip") or "192.168.2.200").strip()
    user = (username or cur.get("rtsp_username") or "admin").strip()
    pwds = [p for p in (password if (password and password != "******") else None, cur.get("rtsp_password"), "Ecavo@123", "Admin@123", "Apml@#2027") if p]
    pwds = list(dict.fromkeys(pwds))

    with httpx.Client(verify=False, timeout=3.5) as client:
        for pwd in pwds:
            auth = httpx.DigestAuth(user, pwd)
            # 1. Try CP Plus / Dahua ChannelTitle API
            for scheme in ("http", "https"):
                try:
                    r = client.get(f"{scheme}://{target_ip}/cgi-bin/configManager.cgi?action=getConfig&name=ChannelTitle", auth=auth)
                    if r.status_code == 200 and "ChannelTitle" in r.text:
                        found: Dict[int, str] = {}
                        for line in r.text.splitlines():
                            m = re.match(r"table\.ChannelTitle\[(\d+)\]\.Name=(.*)", line.strip())
                            if m:
                                ch = int(m.group(1)) + 1
                                name = m.group(2).strip() or f"Channel {ch}"
                                found[ch] = name
                        if found:
                            channels = [
                                {"channel": ch, "name": found[ch], "rtsp_path": f"/cam/realmonitor?channel={ch}&subtype=1", "main_path": f"/cam/realmonitor?channel={ch}&subtype=0"}
                                for ch in sorted(found)
                            ]
                            return {"ip": target_ip, "brand": "cpplus", "channels": channels}
                except Exception:
                    pass

            # 2. Try Hikvision ISAPI (InputProxy/channels then Streaming/channels)
            for scheme in ("https", "http"):
                for ep in ("/ISAPI/ContentMgmt/InputProxy/channels", "/ISAPI/Streaming/channels"):
                    try:
                        r = client.get(f"{scheme}://{target_ip}{ep}", auth=auth)
                        if r.status_code == 200 and "<" in r.text:
                            root = ET.fromstring(r.text)
                            found_hk: Dict[int, str] = {}
                            if "InputProxy" in ep:
                                for node in root.iter():
                                    if node.tag.endswith("InputProxyChannel"):
                                        cid_el = next((c for c in node if c.tag.endswith("id")), None)
                                        name_el = next((c for c in node if c.tag.endswith("name")), None)
                                        if cid_el is not None and cid_el.text and cid_el.text.strip().isdigit():
                                            ch = int(cid_el.text.strip())
                                            found_hk[ch] = (name_el.text.strip() if (name_el is not None and name_el.text) else f"Channel {ch}")
                            else:
                                for node in root.iter():
                                    if node.tag.endswith("StreamingChannel"):
                                        cid_el = next((c for c in node if c.tag.endswith("id")), None)
                                        name_el = next((c for c in node if c.tag.endswith("channelName")), None)
                                        if cid_el is not None and cid_el.text and cid_el.text.strip().isdigit():
                                            raw_id = int(cid_el.text.strip())
                                            if raw_id % 100 in (1, 2):
                                                ch = raw_id // 100
                                                if ch > 0 and ch not in found_hk:
                                                    found_hk[ch] = (name_el.text.strip() if (name_el is not None and name_el.text) else f"Channel {ch}")
                            if found_hk:
                                channels = [
                                    {"channel": ch, "name": found_hk[ch], "rtsp_path": f"/Streaming/Channels/{ch}02", "main_path": f"/Streaming/Channels/{ch}01"}
                                    for ch in sorted(found_hk)
                                ]
                                return {"ip": target_ip, "brand": "hikvision", "channels": channels}
                    except Exception:
                        pass

    return {"ip": target_ip, "brand": "unknown", "channels": []}


@app.get("/api/cameras")
def list_cameras():
    cfg = load_config()
    out = []
    for c in cfg.get("cameras") or []:
        cid = str(c.get("camera_id") or "")
        cw = workers.get(cid)
        out.append({
            **c,
            "rtsp_password": "******" if c.get("rtsp_password") else "",
            "rtsp_url_display": _masked_rtsp_display(c),
            "camera_status": cw.status if cw else "stopped",
            "last_error": getattr(cw, "last_error", "") if cw else "",
            "read_fps": cw.read_fps if cw else 0.0,
            "ai_fps": cw.ai_fps if cw else 0.0,
        })
    return out


@app.post("/api/cameras")
def add_cameras(payload: CameraCreate):
    cur = load_config()
    cams = list(cur.get("cameras") or [])
    existing_nums = [int(c["camera_id"].split("-")[1]) for c in cams if str(c.get("camera_id", "")).startswith("CAM-") and c["camera_id"].split("-")[1].isdigit()]
    next_num = (max(existing_nums) if existing_nums else len(cams)) + 1

    base_ip = (payload.camera_ip or cur.get("camera_ip") or "10.20.10.74").strip()
    base_user = (payload.rtsp_username if payload.rtsp_username is not None else cur.get("rtsp_username") or "admin").strip()
    base_pwd = payload.rtsp_password if (payload.rtsp_password and payload.rtsp_password != "******") else (cur.get("rtsp_password") or "")
    channels = payload.channels or []

    added = []
    if payload.channel_items:
        for item in payload.channel_items:
            ch = int(item.get("channel") or 1)
            cname = str(item.get("name") or f"Ch {ch}").strip()
            rpath = str(item.get("rtsp_path") or f"/cam/realmonitor?channel={ch}&subtype=1").strip()
            cid = f"CAM-{next_num:02d}"
            next_num += 1
            cam_obj = {
                "camera_id": cid,
                "camera_name": f"{cname} ({base_ip})",
                "camera_ip": base_ip,
                "rtsp_port": payload.rtsp_port,
                "rtsp_username": base_user,
                "rtsp_password": base_pwd,
                "rtsp_path": rpath,
                "rtsp_url_override": "",
            }
            cams.append(cam_obj)
            added.append(cid)
    elif channels:
        is_hik = (base_ip == "192.168.2.201") or ("Streaming/Channels" in str(payload.rtsp_path or ""))
        for ch in channels:
            cid = f"CAM-{next_num:02d}"
            next_num += 1
            rpath = f"/Streaming/Channels/{int(ch)}02" if is_hik else f"/cam/realmonitor?channel={int(ch)}&subtype=1"
            cam_obj = {
                "camera_id": cid,
                "camera_name": f"{payload.camera_name or base_ip} (Ch {ch})",
                "camera_ip": base_ip,
                "rtsp_port": payload.rtsp_port,
                "rtsp_username": base_user,
                "rtsp_password": base_pwd,
                "rtsp_path": rpath,
                "rtsp_url_override": "",
            }
            cams.append(cam_obj)
            added.append(cid)
    else:
        cid = f"CAM-{next_num:02d}"
        cam_obj = {
            "camera_id": cid,
            "camera_name": (payload.camera_name or f"Camera {base_ip} ({cid})").strip(),
            "camera_ip": base_ip,
            "rtsp_port": payload.rtsp_port,
            "rtsp_username": base_user,
            "rtsp_password": base_pwd,
            "rtsp_path": (payload.rtsp_path or "/cam/realmonitor?channel=1&subtype=0").strip(),
            "rtsp_url_override": payload.rtsp_url_override.strip(),
        }
        cams.append(cam_obj)
        added.append(cid)

    cur["cameras"] = cams
    _save_site_cameras(cur)
    saved = save_config(cur)
    _sync_workers(saved)
    return {"added": added, "total": len(cams)}


@app.post("/api/cameras/{cam_id}/channel/{channel}")
def switch_camera_channel(
    cam_id: str,
    channel: int,
    rtsp_path: Optional[str] = None,
    camera_name: Optional[str] = None,
):
    cur = load_config()
    cams = list(cur.get("cameras") or [])
    target = next((c for c in cams if c.get("camera_id") == cam_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Camera not found")
    cur_path = str(target.get("rtsp_path") or "")
    is_hik = (target.get("camera_ip") == "192.168.2.201") or ("Streaming/Channels" in cur_path)
    target["rtsp_path"] = rtsp_path or (f"/Streaming/Channels/{int(channel)}02" if is_hik else f"/cam/realmonitor?channel={int(channel)}&subtype=0")
    if camera_name:
        target["camera_name"] = camera_name
    else:
        base_name = str(target.get("camera_name") or target.get("camera_ip") or cam_id).split(" (Ch ")[0]
        target["camera_name"] = f"{base_name} (Ch {int(channel)})"
    if cams and cams[0].get("camera_id") == cam_id:
        cur["rtsp_path"] = target["rtsp_path"]
        cur["camera_name"] = target["camera_name"]
    cur["cameras"] = cams
    _save_site_cameras(cur)
    saved = save_config(cur)
    if cam_id in workers:
        workers[cam_id].last_error = ""
    _sync_workers(saved)
    return {"camera_id": cam_id, "channel": channel, "rtsp_path": target["rtsp_path"], "camera_name": target["camera_name"]}


@app.delete("/api/cameras/{cam_id}")
def delete_camera(cam_id: str):
    cur = load_config()
    cams = list(cur.get("cameras") or [])
    if len(cams) <= 1:
        raise HTTPException(status_code=400, detail="At least one camera must remain")
    new_cams = [c for c in cams if c.get("camera_id") != cam_id]
    if len(new_cams) == len(cams):
        raise HTTPException(status_code=404, detail="Camera not found")
    cur["cameras"] = new_cams
    _save_site_cameras(cur)
    saved = save_config(cur)
    _sync_workers(saved)
    return {"deleted": cam_id, "total": len(new_cams)}


async def _mjpeg_generator(w: SingleCameraWorker):
    last_bytes = None
    while True:
        jpg = w.latest_jpeg
        if jpg and jpg is not last_bytes:
            last_bytes = jpg
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        await asyncio.sleep(0.06)


@app.get("/api/cameras/{cam_id}/mjpeg")
async def stream_camera_mjpeg(cam_id: str):
    w = _get_worker(cam_id)
    return StreamingResponse(_mjpeg_generator(w), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream/mjpeg")
async def stream_mjpeg(camera_id: Optional[str] = None):
    w = _get_worker(camera_id)
    return StreamingResponse(_mjpeg_generator(w), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream/snapshot")
def stream_snapshot(camera_id: Optional[str] = None):
    w = _get_worker(camera_id)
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
    for cw in workers.values():
        cw.reload_gallery()
    return rec


@app.delete("/api/faces/{face_id}")
def remove_face(face_id: str):
    if not db.delete_enrolled_face(face_id):
        raise HTTPException(status_code=404, detail="Face not found")
    for cw in workers.values():
        cw.reload_gallery()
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
