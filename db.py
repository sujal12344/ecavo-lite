"""Lightweight SQLite + local snapshot storage for Ecavo Lite."""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import DB_PATH, SNAPSHOT_DIR

_DB_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS enrolled_faces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'employee',
                    department TEXT NOT NULL DEFAULT '',
                    embedding_json TEXT NOT NULL,
                    thumbnail_path TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    description TEXT NOT NULL,
                    person_name TEXT DEFAULT '',
                    missing_items_json TEXT DEFAULT '[]',
                    confidence REAL DEFAULT 0.0,
                    snapshot_path TEXT,
                    full_snapshot_path TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_events (
                    id TEXT PRIMARY KEY,
                    person_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    matched INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    snapshot_path TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_face_events_created ON face_events(created_at DESC);
                """
            )
            conn.commit()
        finally:
            conn.close()


def save_snapshot_image(frame: np.ndarray, prefix: str) -> Optional[str]:
    if frame is None or frame.size == 0:
        return None
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    fpath = SNAPSHOT_DIR / fname
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return None
    fpath.write_bytes(buf.tobytes())
    return f"/snapshots/{fname}"


def delete_snapshot_rel(rel_path: Optional[str]) -> None:
    if not rel_path or not rel_path.startswith("/snapshots/"):
        return
    fname = rel_path.split("/snapshots/", 1)[-1]
    target = (SNAPSHOT_DIR / fname).resolve()
    try:
        target.relative_to(SNAPSHOT_DIR.resolve())
        if target.is_file():
            target.unlink()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Enrolled Faces
# ---------------------------------------------------------------------------
def add_enrolled_face(
    name: str,
    role: str,
    department: str,
    embedding: List[float],
    thumbnail_frame: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    fid = uuid.uuid4().hex[:12]
    thumb = save_snapshot_image(thumbnail_frame, "enrolled") if thumbnail_frame is not None else None
    created_at = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO enrolled_faces (id, name, role, department, embedding_json, thumbnail_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (fid, name.strip(), role.strip().lower(), department.strip(), json.dumps(embedding), thumb, created_at),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": fid,
        "name": name.strip(),
        "role": role.strip().lower(),
        "department": department.strip(),
        "thumbnail_path": thumb,
        "created_at": created_at,
    }


def list_enrolled_faces(include_embeddings: bool = False) -> List[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute("SELECT * FROM enrolled_faces ORDER BY created_at DESC").fetchall()
        finally:
            conn.close()
    out = []
    for r in rows:
        item = {
            "id": r["id"],
            "name": r["name"],
            "role": r["role"],
            "department": r["department"],
            "thumbnail_path": r["thumbnail_path"],
            "created_at": r["created_at"],
        }
        if include_embeddings:
            item["embedding"] = json.loads(r["embedding_json"])
        out.append(item)
    return out


def delete_enrolled_face(face_id: str) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute("SELECT thumbnail_path FROM enrolled_faces WHERE id = ?", (face_id,)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM enrolled_faces WHERE id = ?", (face_id,))
            conn.commit()
        finally:
            conn.close()
    delete_snapshot_rel(row["thumbnail_path"])
    return True


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
def create_alert(
    alert_type: str,
    severity: str,
    description: str,
    person_name: str = "",
    missing_items: Optional[List[str]] = None,
    confidence: float = 0.0,
    crop_frame: Optional[np.ndarray] = None,
    full_frame: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    aid = uuid.uuid4().hex[:12]
    snap = save_snapshot_image(crop_frame, f"alert_{alert_type}") if crop_frame is not None else None
    full_snap = save_snapshot_image(full_frame, f"full_{alert_type}") if full_frame is not None else None
    created_at = _utc_now_iso()
    missing_json = json.dumps(missing_items or [])
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO alerts (
                    id, alert_type, severity, description, person_name,
                    missing_items_json, confidence, snapshot_path, full_snapshot_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    aid, alert_type, severity, description, person_name,
                    missing_json, round(float(confidence), 3), snap, full_snap, created_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": aid,
        "alert_type": alert_type,
        "severity": severity,
        "description": description,
        "person_name": person_name,
        "missing_items": missing_items or [],
        "confidence": round(float(confidence), 3),
        "snapshot_path": snap,
        "full_snapshot_path": full_snap,
        "status": "active",
        "created_at": created_at,
    }


def list_alerts(alert_type: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            if alert_type and alert_type != "all":
                rows = conn.execute(
                    "SELECT * FROM alerts WHERE alert_type = ? ORDER BY created_at DESC LIMIT ?",
                    (alert_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        finally:
            conn.close()
    return [
        {
            "id": r["id"],
            "alert_type": r["alert_type"],
            "severity": r["severity"],
            "description": r["description"],
            "person_name": r["person_name"],
            "missing_items": json.loads(r["missing_items_json"] or "[]"),
            "confidence": r["confidence"],
            "snapshot_path": r["snapshot_path"],
            "full_snapshot_path": r["full_snapshot_path"],
            "status": r["status"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def acknowledge_alert(alert_id: str) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute("UPDATE alerts SET status = 'acknowledged' WHERE id = ?", (alert_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def delete_alert(alert_id: str) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute("SELECT snapshot_path, full_snapshot_path FROM alerts WHERE id = ?", (alert_id,)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM alerts WHERE id = ?", (alert_id,))
            conn.commit()
        finally:
            conn.close()
    delete_snapshot_rel(row["snapshot_path"])
    delete_snapshot_rel(row["full_snapshot_path"])
    return True


def flush_alerts() -> int:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute("SELECT snapshot_path, full_snapshot_path FROM alerts").fetchall()
            cur = conn.execute("DELETE FROM alerts")
            conn.commit()
            count = cur.rowcount
        finally:
            conn.close()
    for r in rows:
        delete_snapshot_rel(r["snapshot_path"])
        delete_snapshot_rel(r["full_snapshot_path"])
    return count


# ---------------------------------------------------------------------------
# Face Access Events
# ---------------------------------------------------------------------------
def record_face_event(
    person_name: str,
    role: str,
    matched: bool,
    confidence: float,
    crop_frame: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    eid = uuid.uuid4().hex[:12]
    snap = save_snapshot_image(crop_frame, "face_evt") if crop_frame is not None else None
    created_at = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO face_events (id, person_name, role, matched, confidence, snapshot_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, person_name, role, 1 if matched else 0, round(float(confidence), 3), snap, created_at),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": eid,
        "person_name": person_name,
        "role": role,
        "matched": matched,
        "confidence": round(float(confidence), 3),
        "snapshot_path": snap,
        "created_at": created_at,
    }


def list_face_events(limit: int = 100) -> List[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute("SELECT * FROM face_events ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        finally:
            conn.close()
    return [
        {
            "id": r["id"],
            "person_name": r["person_name"],
            "role": r["role"],
            "matched": bool(r["matched"]),
            "confidence": r["confidence"],
            "snapshot_path": r["snapshot_path"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
