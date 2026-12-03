"""Unit & integration tests for Ecavo Lite (1 Camera: PPE Kit + Face Recognition)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

LITE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LITE_DIR))

import config  # noqa: E402
import db  # noqa: E402
from engines import is_valid_human_box, has_valid_human_face  # noqa: E402


class EcavoLiteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = db.DB_PATH
        self._orig_snap = db.SNAPSHOT_DIR
        self._orig_cfg = config.CONFIG_PATH
        db.DB_PATH = Path(self._tmp.name) / "test.db"
        db.SNAPSHOT_DIR = Path(self._tmp.name) / "snapshots"
        config.CONFIG_PATH = Path(self._tmp.name) / "config.json"
        db.init_db()

    def tearDown(self):
        db.DB_PATH = self._orig_db
        db.SNAPSHOT_DIR = self._orig_snap
        config.CONFIG_PATH = self._orig_cfg
        self._tmp.cleanup()

    def test_default_camera_ip_and_rtsp_builder(self):
        cfg = config.load_config()
        self.assertEqual(cfg["camera_ip"], "192.168.10.252")
        self.assertEqual(cfg["rtsp_username"], "admin")
        self.assertEqual(cfg["rtsp_password"], "Ecavo@123")
        default_url = config.build_rtsp_url(cfg)
        self.assertEqual(default_url, "rtsp://admin:Ecavo%40123@192.168.10.252:554/cam/realmonitor?channel=1&subtype=0")
        url = config.build_rtsp_url({**cfg, "rtsp_username": "admin", "rtsp_password": "secret"})
        self.assertEqual(url, "rtsp://admin:secret@192.168.10.252:554/cam/realmonitor?channel=1&subtype=0")

    def test_sqlite_alerts_and_faces_crud(self):
        crop = np.zeros((64, 64, 3), dtype=np.uint8)
        face = db.add_enrolled_face("Test Worker", "employee", "Plant", [0.1] * 512, thumbnail_frame=crop)
        self.assertEqual(len(db.list_enrolled_faces()), 1)
        self.assertTrue(db.delete_enrolled_face(face["id"]))
        self.assertEqual(len(db.list_enrolled_faces()), 0)

        a1 = db.create_alert(
            alert_type="ppe_violation",
            severity="high",
            description="Missing helmet",
            person_name="Person #1",
            missing_items=["helmet"],
            confidence=0.88,
            crop_frame=crop,
            full_frame=crop,
        )
        self.assertEqual(len(db.list_alerts("ppe_violation")), 1)
        self.assertTrue(db.acknowledge_alert(a1["id"]))
        self.assertEqual(db.list_alerts()[0]["status"], "acknowledged")
        self.assertTrue(db.delete_alert(a1["id"]))
        self.assertEqual(len(db.list_alerts()), 0)

    def test_human_and_face_filters(self):
        self.assertFalse(is_valid_human_box([100, 220, 133, 264], 0.55, 1024, 576))
        self.assertTrue(is_valid_human_box([300, 140, 385, 360], 0.72, 1024, 576))
        self.assertFalse(has_valid_human_face({"matched": False, "det_score": 0.31, "face_box": [1, 2, 20, 20]}))
        self.assertTrue(has_valid_human_face({"matched": False, "det_score": 0.52, "face_box": [1, 2, 40, 40]}))

    def test_fastapi_routes_smoke(self):
        from fastapi.testclient import TestClient
        import app as lite_app

        with patch.dict(os.environ, {"ECAVO_NO_AUTOSTART": "1"}):
            with TestClient(lite_app.app) as client:
                r_health = client.get("/api/health")
                self.assertEqual(r_health.status_code, 200)
                r_cfg = client.get("/api/config")
                self.assertEqual(r_cfg.status_code, 200)
                self.assertEqual(r_cfg.json()["camera_ip"], "192.168.10.252")
                r_alerts = client.get("/api/alerts")
                self.assertEqual(r_alerts.status_code, 200)
                r_faces = client.get("/api/faces")
                self.assertEqual(r_faces.status_code, 200)
                r_ui = client.get("/")
                self.assertEqual(r_ui.status_code, 200)
                r_site = client.post("/api/site/prayagraj_office")
                self.assertEqual(r_site.status_code, 200)
                self.assertEqual(r_site.json()["camera_ip"], "192.168.10.252")
                r_add = client.post("/api/cameras", json={"channels": [2, 4, 7]})
                self.assertEqual(r_add.status_code, 200)
                self.assertEqual(len(r_add.json()["added"]), 3)
                r_ch = client.post("/api/cameras/CAM-01/channel/4")
                self.assertEqual(r_ch.status_code, 200)
                self.assertIn("channel=4", r_ch.json()["rtsp_path"])
                r_del = client.delete(f"/api/cameras/{r_add.json()['added'][0]}")
                self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()
