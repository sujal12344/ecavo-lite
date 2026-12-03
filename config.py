"""Bare-minimum configuration for Ecavo Lite (1 Camera: PPE Kit + Face Recognition)."""

import json
import os
import urllib.parse
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
DB_PATH = DATA_DIR / "ecavo_lite.db"
CONFIG_PATH = DATA_DIR / "config.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR = BASE_DIR / "models"


def resolve_model_path(filename: str) -> str:
    return str(MODELS_DIR / filename)


# Calibrated Vision Thresholds
PERSON_DETECTION_CONFIDENCE = 0.55
PERSON_TRACK_CONF = 0.28
NMS_IOU_THRESHOLD = 0.60

PPE_DETECTION_CONFIDENCE = 0.42
PPE_VIOLATION_CONFIRM_STREAK = 4
PPE_ALERT_COOLDOWN_SECONDS = 60.0

FACE_DETECTION_CONFIDENCE = 0.45
FACE_MATCH_THRESHOLD = 0.52
FACE_ALERT_COOLDOWN_SECONDS = 120.0

ALL_PPE_CLASSES = ["helmet", "vest", "goggles", "mask", "gloves", "safety_shoe"]

DEFAULT_CONFIG: Dict[str, Any] = {
    "camera_id": "CAM-01",
    "camera_name": "Prayagraj Office NVR (192.168.2.200)",
    "camera_ip": "192.168.2.200",
    "rtsp_port": 554,
    "rtsp_username": "admin",
    "rtsp_password": "Ecavo@123",
    "rtsp_path": "/cam/realmonitor?channel=1&subtype=0",
    "rtsp_url_override": "",
    "ppe_enabled": True,
    "face_enabled": True,
    "required_ppe_items": ["helmet", "vest", "goggles", "mask", "gloves", "safety_shoe"],
    "ai_fps": 6.0,
    "active_site": "prayagraj_office",
    "cameras": [],
    "site_cameras": {},
}

SITE_PRESETS: Dict[str, Dict[str, Any]] = {
    "apml_goregaon": {
        "label": "APML Goregaon",
        "camera_name": "APML Goregaon Camera (10.20.10.74)",
        "camera_ip": "10.20.10.74",
        "rtsp_port": 554,
        "rtsp_username": "admin",
        "rtsp_password": "Apml@#2027",
        "rtsp_path": "/cam/realmonitor?channel=1&subtype=0",
        "rtsp_url_override": "",
        "wifi_ssid": "APML-GOREGAON",
    },
    "prayagraj_office": {
        "label": "Prayagraj (.200)",
        "camera_name": "Prayagraj CP Plus NVR (192.168.2.200)",
        "camera_ip": "192.168.2.200",
        "rtsp_port": 554,
        "rtsp_username": "admin",
        "rtsp_password": "Ecavo@123",
        "rtsp_path": "/cam/realmonitor?channel=1&subtype=0",
        "rtsp_url_override": "",
        "wifi_ssid": "Ecavo_Office_5G",
    },
    "prayagraj_hikvision": {
        "label": "Prayagraj (.201)",
        "camera_name": "Prayagraj Hikvision NVR (192.168.2.201)",
        "camera_ip": "192.168.2.201",
        "rtsp_port": 554,
        "rtsp_username": "admin",
        "rtsp_password": "Ecavo@123",
        "rtsp_path": "/Streaming/Channels/102",
        "rtsp_url_override": "",
        "wifi_ssid": "Ecavo_Office_5G",
    },
}


def build_rtsp_url(cfg: Dict[str, Any]) -> str:
    override = str(cfg.get("rtsp_url_override") or "").strip()
    if override:
        return override
    ip = str(cfg.get("camera_ip") or "192.168.2.200").strip()
    port = int(cfg.get("rtsp_port") or 554)
    user = str(cfg.get("rtsp_username") or "").strip()
    pwd = str(cfg.get("rtsp_password") or "").strip()
    path = str(cfg.get("rtsp_path") or "/cam/realmonitor?channel=1&subtype=0").strip()
    if not path.startswith("/"):
        path = "/" + path
    if user and pwd:
        enc_user = urllib.parse.quote(user, safe="")
        enc_pwd = urllib.parse.quote(pwd, safe="")
        return f"rtsp://{enc_user}:{enc_pwd}@{ip}:{port}{path}"
    if user:
        enc_user = urllib.parse.quote(user, safe="")
        return f"rtsp://{enc_user}@{ip}:{port}{path}"
    return f"rtsp://{ip}:{port}{path}"


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
                if saved.get("camera_ip") == "192.168.2.34":
                    cfg["camera_ip"] = "192.168.2.200"
                    cfg["camera_name"] = DEFAULT_CONFIG["camera_name"]
                    cfg["rtsp_password"] = "Ecavo@123"
                if not saved.get("rtsp_password"):
                    cfg["rtsp_password"] = DEFAULT_CONFIG["rtsp_password"]
                if cfg.get("camera_ip") == "10.20.10.74":
                    cfg["active_site"] = "apml_goregaon"
                elif cfg.get("camera_ip") == "192.168.2.201":
                    cfg["active_site"] = "prayagraj_hikvision"
                elif cfg.get("camera_ip") in ("192.168.2.200", "192.168.10.252"):
                    cfg["active_site"] = "prayagraj_office"
        except Exception:
            pass
    # Allow optional env override on first boot
    env_rtsp = os.getenv("ECAVO_RTSP_URL", "").strip()
    if env_rtsp and not cfg.get("rtsp_url_override"):
        cfg["rtsp_url_override"] = env_rtsp

    if not isinstance(cfg.get("cameras"), list) or not cfg["cameras"]:
        cfg["cameras"] = [
            {
                "camera_id": str(cfg.get("camera_id") or "CAM-01"),
                "camera_name": str(cfg.get("camera_name") or "APML Goregaon Camera (10.20.10.74)"),
                "camera_ip": str(cfg.get("camera_ip") or "10.20.10.74"),
                "rtsp_port": int(cfg.get("rtsp_port") or 554),
                "rtsp_username": str(cfg.get("rtsp_username") or "admin"),
                "rtsp_password": str(cfg.get("rtsp_password") or ""),
                "rtsp_path": str(cfg.get("rtsp_path") or "/cam/realmonitor?channel=1&subtype=0"),
                "rtsp_url_override": str(cfg.get("rtsp_url_override") or ""),
            }
        ]
    return cfg


def save_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    CONFIG_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged
