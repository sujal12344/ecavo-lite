"""Bare-minimum AI engines and single-camera RTSP worker for Ecavo Lite (PPE Kit + Face Recognition)."""

from __future__ import annotations

import logging
import math
import os
import socket
import threading
import time
import urllib.parse
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

import db
from config import (
    ALL_PPE_CLASSES,
    FACE_ALERT_COOLDOWN_SECONDS,
    FACE_MATCH_THRESHOLD,
    NMS_IOU_THRESHOLD,
    PERSON_DETECTION_CONFIDENCE,
    PERSON_TRACK_CONF,
    PPE_ALERT_COOLDOWN_SECONDS,
    PPE_DETECTION_CONFIDENCE,
    PPE_VIOLATION_CONFIRM_STREAK,
    build_rtsp_url,
    resolve_model_path,
)

cv2.setNumThreads(1)
logger = logging.getLogger("ecavo_lite.engines")

ANTELOPE_DET_SIZE = 320
ANTELOPE_STRIDES = [8, 16, 32]
ANTELOPE_NUM_ANCHORS = 2
ANTELOPE_REC_SIZE = 112

PPE_CLASS_MAP = {
    0: "gloves",
    1: "vest",
    2: "goggles",
    3: "helmet",
    4: "mask",
    5: "safety_shoe",
}


def _generate_stride_anchors() -> Dict[int, np.ndarray]:
    anchors_by_stride: Dict[int, np.ndarray] = {}
    for stride in ANTELOPE_STRIDES:
        feat = ANTELOPE_DET_SIZE // stride
        anchors = []
        for i in range(feat):
            for j in range(feat):
                cx = float(j * stride)
                cy = float(i * stride)
                for _ in range(ANTELOPE_NUM_ANCHORS):
                    anchors.append([cx, cy])
        anchors_by_stride[stride] = np.array(anchors, dtype=np.float32)
    return anchors_by_stride


_STRIDE_ANCHORS = _generate_stride_anchors()


def _decode_stride(
    scores: np.ndarray,
    bbox_deltas: np.ndarray,
    kps_deltas: np.ndarray,
    anchors: np.ndarray,
    stride: int,
    score_thresh: float,
) -> List[dict]:
    scores = scores.reshape(-1)
    mask = scores >= score_thresh
    if not np.any(mask):
        return []
    valid_scores = scores[mask]
    valid_anchors = anchors[mask]
    valid_bbox = bbox_deltas.reshape(-1, 4)[mask] * stride
    valid_kps = kps_deltas.reshape(-1, 10)[mask] * stride

    x1 = valid_anchors[:, 0] - valid_bbox[:, 0]
    y1 = valid_anchors[:, 1] - valid_bbox[:, 1]
    x2 = valid_anchors[:, 0] + valid_bbox[:, 2]
    y2 = valid_anchors[:, 1] + valid_bbox[:, 3]

    n = len(valid_scores)
    kps = np.zeros((n, 5, 2), dtype=np.float32)
    for k in range(5):
        kps[:, k, 0] = valid_anchors[:, 0] + valid_kps[:, k * 2]
        kps[:, k, 1] = valid_anchors[:, 1] + valid_kps[:, k * 2 + 1]

    return [
        {
            "score": float(valid_scores[i]),
            "box": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
            "kps": kps[i].tolist(),
        }
        for i in range(n)
    ]


def _nms(faces: List[dict], iou_thresh: float = 0.4) -> List[dict]:
    if not faces:
        return []
    faces = sorted(faces, key=lambda f: f["score"], reverse=True)
    keep = []
    while faces:
        best = faces.pop(0)
        keep.append(best)
        b = best["box"]
        b_area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        remaining = []
        for f in faces:
            r = f["box"]
            ix1, iy1 = max(b[0], r[0]), max(b[1], r[1])
            ix2, iy2 = min(b[2], r[2]), min(b[3], r[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            r_area = max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
            union = b_area + r_area - inter
            if union > 0 and (inter / union) < iou_thresh:
                remaining.append(f)
        faces = remaining
    return keep


def _align_crop_112(img: np.ndarray, kps: list) -> np.ndarray:
    dst = np.array(
        [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
        dtype=np.float32,
    )
    src = np.array(kps, dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        xs, ys = [p[0] for p in kps], [p[1] for p in kps]
        mx, my = (max(xs) - min(xs)) * 0.3, (max(ys) - min(ys)) * 0.3
        h, w = img.shape[:2]
        crop = img[max(0, int(min(ys) - my)):min(h, int(max(ys) + my)), max(0, int(min(xs) - mx)):min(w, int(max(xs) + mx))]
        return cv2.resize(crop if crop.size else img, (ANTELOPE_REC_SIZE, ANTELOPE_REC_SIZE))
    return cv2.warpAffine(img, M, (ANTELOPE_REC_SIZE, ANTELOPE_REC_SIZE), flags=cv2.INTER_LINEAR)


def is_valid_human_box(box, conf: float, frame_w: int, frame_h: int, is_confirmed_track: bool = False) -> bool:
    """Rejects static fixtures (door handles, railing posts) while accepting real humans."""
    if box is None or len(box) < 4 or frame_w <= 0 or frame_h <= 0:
        return False
    bw = float(box[2] - box[0])
    bh = float(box[3] - box[1])
    if bw <= 0.0 or bh <= 0.0:
        return False

    aspect = bh / max(1.0, bw)
    if not (0.38 <= aspect <= 4.00):
        return False
    if aspect < 0.50 and conf < 0.50:
        return False

    if bh < max(42.0, frame_h * 0.052) or bw < max(20.0, frame_w * 0.020):
        return False
    if is_confirmed_track:
        return conf >= 0.30
    if conf < 0.35:
        return False

    small_or_narrow = (
        bh < max(76.0, frame_h * 0.095)
        or bw < max(35.0, frame_w * 0.028)
        or (bw * bh) < (frame_w * frame_h * 0.0042)
    )
    if small_or_narrow and conf < max(PERSON_DETECTION_CONFIDENCE, 0.56):
        return False
    return True


def has_valid_human_face(identity: Optional[dict]) -> bool:
    if not isinstance(identity, dict):
        return False
    if identity.get("matched"):
        return True
    return bool(identity.get("face_box")) and float(identity.get("det_score", 0.0)) >= 0.40


class LiteFaceEngine:
    """AnteLoPe v2 SCRFD + ArcFace 512-d face engine with YuNet+SFace fallback."""

    _instance: Optional["LiteFaceEngine"] = None

    def __init__(self):
        self._lock = threading.Lock()
        self._use_antelope = False
        self._use_ort = False
        self.cosine_threshold = FACE_MATCH_THRESHOLD
        self.gallery: Dict[str, dict] = {}

        det_path = resolve_model_path("antelopev2_detection.onnx")
        rec_path = resolve_model_path("antelopev2_recognition.onnx")

        if os.path.exists(det_path) and os.path.exists(rec_path):
            try:
                import onnxruntime as ort

                provs = ort.get_available_providers()
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in provs else ["CPUExecutionProvider"]
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = 2
                opts.log_severity_level = 3
                self._det_session = ort.InferenceSession(det_path, sess_options=opts, providers=providers)
                self._rec_session = ort.InferenceSession(rec_path, sess_options=opts, providers=providers)
                self._det_input_name = self._det_session.get_inputs()[0].name
                self._rec_input_name = self._rec_session.get_inputs()[0].name
                self._use_ort = True
                self._use_antelope = True
                logger.info(f"FaceEngine: AnteLoPe v2 loaded via ONNXRuntime ({self._det_session.get_providers()})")
            except Exception as exc:
                logger.warning(f"ONNXRuntime AnteLoPe load failed ({exc}), trying cv2.dnn...")
                try:
                    self._det_net = cv2.dnn.readNetFromONNX(det_path)
                    self._rec_net = cv2.dnn.readNetFromONNX(rec_path)
                    self._det_out_names = self._det_net.getUnconnectedOutLayersNames()
                    self._use_antelope = True
                    logger.info("FaceEngine: AnteLoPe v2 loaded via cv2.dnn CPU")
                except Exception as cv_exc:
                    logger.warning(f"cv2.dnn AnteLoPe failed ({cv_exc}), using YuNet+SFace fallback")

        if not self._use_antelope:
            yunet_path = resolve_model_path("face_detection_yunet_2023mar.onnx")
            sface_path = resolve_model_path("face_recognition_sface_2021dec.onnx")
            if not (os.path.exists(yunet_path) and os.path.exists(sface_path)):
                raise FileNotFoundError(f"Face models not found in {os.path.dirname(yunet_path)}")
            self.detector = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.6, 0.3, 5000)
            self.recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
            self.cosine_threshold = 0.34  # Calibrated cosine threshold for 128-d SFace (OpenCV FR_COSINE)
            logger.info("FaceEngine: YuNet+SFace loaded (128-d)")

        self.embedding_dim = 512 if self._use_antelope else 128

    @classmethod
    def get_instance(cls) -> "LiteFaceEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def sync_gallery(self, rows: List[dict]) -> None:
        new_gallery: Dict[str, dict] = {}
        for r in rows:
            emb = r.get("embedding")
            if not emb:
                continue
            arr = np.asarray(emb, dtype=np.float32).reshape(-1)
            if arr.size != self.embedding_dim:
                continue
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            new_gallery[str(r["id"])] = {
                "id": str(r["id"]),
                "name": r["name"],
                "role": r.get("role", "employee"),
                "department": r.get("department", ""),
                "embedding": arr,
            }
        self.gallery = new_gallery

    def detect_faces(self, img: np.ndarray, score_threshold: float = 0.35) -> List[dict]:
        h, w = img.shape[:2]
        if h < 10 or w < 10:
            return []
        if not self._use_antelope:
            resized = cv2.resize(img, (320, 320), interpolation=cv2.INTER_LINEAR)
            with self._lock:
                self.detector.setInputSize((320, 320))
                self.detector.setScoreThreshold(score_threshold)
                ok, raw_faces = self.detector.detect(resized)
            if not ok or raw_faces is None:
                return []
            sx, sy = w / 320.0, h / 320.0
            return [
                {
                    "score": float(f[14]),
                    "box": [float(f[0] * sx), float(f[1] * sy), float((f[0] + f[2]) * sx), float((f[1] + f[3]) * sy)],
                    "kps": [[float(f[4 + i * 2] * sx), float(f[5 + i * 2] * sy)] for i in range(5)],
                    "_yunet_raw": f,
                }
                for f in raw_faces
            ]

        scale = ANTELOPE_DET_SIZE / max(h, w)
        nw, nh = int(w * scale), int(h * scale)
        padded = np.zeros((ANTELOPE_DET_SIZE, ANTELOPE_DET_SIZE, 3), dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(padded, 1.0 / 128.0, (ANTELOPE_DET_SIZE, ANTELOPE_DET_SIZE), (127.5, 127.5, 127.5), swapRB=True)
        if self._use_ort:
            outputs = self._det_session.run(None, {self._det_input_name: blob.astype(np.float32)})
        else:
            with self._lock:
                self._det_net.setInput(blob)
                outputs = self._det_net.forward(self._det_out_names)

        all_faces: List[dict] = []
        if len(outputs) == 9:
            for idx, stride in enumerate(ANTELOPE_STRIDES):
                all_faces.extend(
                    _decode_stride(outputs[idx], outputs[idx + 3], outputs[idx + 6], _STRIDE_ANCHORS[stride], stride, score_threshold)
                )
        all_faces = _nms(all_faces, 0.4)
        inv = 1.0 / scale
        for f in all_faces:
            b = f["box"]
            f["box"] = [max(0.0, min(float(w), b[0] * inv)), max(0.0, min(float(h), b[1] * inv)), max(0.0, min(float(w), b[2] * inv)), max(0.0, min(float(h), b[3] * inv))]
            f["kps"] = [[max(0.0, min(float(w), p[0] * inv)), max(0.0, min(float(h), p[1] * inv))] for p in f["kps"]]
        return all_faces

    def extract_feature(self, img: np.ndarray, face: dict) -> np.ndarray:
        if not self._use_antelope:
            raw = face.get("_yunet_raw")
            if raw is None:
                b, kp = face["box"], face["kps"]
                raw = np.array([b[0], b[1], b[2] - b[0], b[3] - b[1]] + [v for p in kp for v in p] + [face["score"]], dtype=np.float32)
            with self._lock:
                aligned = self.recognizer.alignCrop(img, raw)
                feat = self.recognizer.feature(aligned)
            feat = feat.reshape(1, -1).astype(np.float32)
        else:
            aligned = _align_crop_112(img, face["kps"])
            blob = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (ANTELOPE_REC_SIZE, ANTELOPE_REC_SIZE), (127.5, 127.5, 127.5), swapRB=True)
            if self._use_ort:
                feat = self._rec_session.run(None, {self._rec_input_name: blob.astype(np.float32)})[0]
            else:
                with self._lock:
                    self._rec_net.setInput(blob)
                    feat = self._rec_net.forward()
            feat = feat.reshape(1, -1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        return feat / norm if norm > 0 else feat

    def extract_embedding_from_image(self, img: np.ndarray) -> Optional[Tuple[List[float], np.ndarray]]:
        """Detects largest face in an enrollment image and returns (embedding_list, face_crop)."""
        faces = self.detect_faces(img, score_threshold=0.35)
        if not faces:
            return None
        faces.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]), reverse=True)
        face = faces[0]
        feat = self.extract_feature(img, face).reshape(-1).tolist()
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face["box"]]
        pad_x, pad_y = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
        crop = img[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
        return feat, crop if crop.size > 0 else img

    def process_person_face(self, frame: np.ndarray, person_box: np.ndarray) -> Optional[dict]:
        fh, fw = frame.shape[:2]
        px1, py1, px2, py2 = [max(0, int(v)) for v in person_box[:4]]
        px2, py2 = min(fw, px2), min(fh, py2)
        pw, ph = px2 - px1, py2 - py1
        if pw < 18 or ph < 32:
            return None

        roi = frame[py1:min(fh, py1 + int(ph * 0.58)), px1:px2]
        if roi.shape[0] < 16 or roi.shape[1] < 16:
            return None

        faces = self.detect_faces(roi, score_threshold=0.30)
        if not faces:
            return None
        faces.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]), reverse=True)
        face = faces[0]
        bx1, by1, bx2, by2 = face["box"]
        if (bx2 - bx1) < 16 or (by2 - by1) < 16:
            return None

        g_face = {
            "score": face["score"],
            "box": [bx1 + px1, by1 + py1, bx2 + px1, by2 + py1],
            "kps": [[p[0] + px1, p[1] + py1] for p in face["kps"]],
        }
        if "_yunet_raw" in face:
            g_face["_yunet_raw"] = face["_yunet_raw"]

        feat = self.extract_feature(frame, g_face).reshape(-1)
        best_person, best_score = None, -1.0
        for pdata in self.gallery.values():
            score = float(np.dot(feat, pdata["embedding"]))
            if score > best_score:
                best_score, best_person = score, pdata
        best_score = max(0.0, best_score)
        abs_box = [int(px1 + bx1), int(py1 + by1), int(px1 + bx2), int(py1 + by2)]

        if best_person and best_score >= self.cosine_threshold:
            return {
                "matched": True,
                "person_id": best_person["id"],
                "name": best_person["name"],
                "role": best_person["role"],
                "confidence": round(best_score, 3),
                "det_score": round(float(face["score"]), 3),
                "face_box": abs_box,
            }
        return {
            "matched": False,
            "person_id": None,
            "name": "Unknown Visitor",
            "role": "visitor",
            "confidence": round(best_score, 3),
            "det_score": round(float(face["score"]), 3),
            "face_box": abs_box,
        }


class LitePPEEngine:
    """YOLOv8n PPE safety kit compliance detector."""

    _instance: Optional["LitePPEEngine"] = None

    def __init__(self):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_path = resolve_model_path("ppe_yolov8n.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"PPE model not found at {model_path}")
        self.model = YOLO(model_path)
        if self.device == "cuda":
            try:
                self.model.to("cuda")
            except Exception:
                pass
        logger.info(f"PPEEngine loaded on {self.device.upper()} from {model_path}")

    @classmethod
    def get_instance(cls) -> "LitePPEEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def check_compliance(self, person_crop: np.ndarray, required_items: Optional[List[str]] = None) -> Dict[str, Any]:
        req = [i.lower().strip() for i in (required_items or ALL_PPE_CLASSES) if i]
        if person_crop is None or person_crop.size == 0 or person_crop.shape[0] < 30 or person_crop.shape[1] < 20:
            return {"compliant": True, "detected": [], "present": [], "missing": [], "required": req, "detections": []}

        results = self.model(person_crop, device=self.device, conf=PPE_DETECTION_CONFIDENCE, imgsz=320, verbose=False)
        boxes = results[0].boxes
        detections = []
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                raw_name = self.model.names.get(cls_id, PPE_CLASS_MAP.get(cls_id, "unknown"))
                norm_cls = raw_name.lower().strip().replace(" ", "_")
                detections.append({
                    "class": norm_cls,
                    "confidence": round(float(box.conf.item()), 3),
                    "box": [int(v) for v in box.xyxy[0].tolist()],
                })
        detected_set = {d["class"] for d in detections}
        present = [item for item in req if item in detected_set]
        missing = [item for item in req if item not in detected_set]
        return {
            "compliant": len(missing) == 0,
            "detected": sorted(detected_set),
            "present": present,
            "missing": missing,
            "required": req,
            "detections": detections,
        }

    @staticmethod
    def render_overlay(frame: np.ndarray, person_box: List[int], compliance: Dict[str, Any]) -> None:
        px1, py1, px2, py2 = [int(v) for v in person_box[:4]]
        h, w = frame.shape[:2]
        is_ok = compliance.get("compliant", False)
        missing = compliance.get("missing", [])
        req = compliance.get("required", ALL_PPE_CLASSES)

        if is_ok:
            border_col, badge_bg = (0, 230, 118), (0, 180, 50)
            label = f"PPE OK ({', '.join(r.replace('_', ' ').upper() for r in req)})" if req else "PPE OK"
        else:
            border_col, badge_bg = (0, 0, 255), (0, 0, 220)
            label = f"NO PPE: MISSING {', '.join(m.replace('_', ' ').upper() for m in missing)}"

        cv2.rectangle(frame, (px1, py1), (px2, py2), border_col, 2, cv2.LINE_AA)
        for det in compliance.get("detections", []):
            gx1, gy1, gx2, gy2 = det["box"]
            g_col = (0, 255, 128) if det["class"] in ("helmet", "vest") else (0, 220, 255)
            cv2.rectangle(
                frame,
                (max(0, min(w - 1, px1 + gx1)), max(0, min(h - 1, py1 + gy1))),
                (max(0, min(w - 1, px1 + gx2)), max(0, min(h - 1, py1 + gy2))),
                g_col,
                1,
                cv2.LINE_AA,
            )

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        bx1 = max(4, min(w - tw - 12, px1))
        by2 = py1 - 2 if py1 - th - 10 > 4 else py1 + th + 8
        by1 = by2 - th - 6
        cv2.rectangle(frame, (bx1, by1), (bx1 + tw + 8, by2), badge_bg, -1)
        cv2.putText(frame, label, (bx1 + 4, by2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)


class LitePersonEngine:
    """Shared singleton YOLOv11 person detector so multiple cameras share one model in RAM."""

    _instance: Optional["LitePersonEngine"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        person_path = resolve_model_path("yolo11s.pt")
        if not os.path.exists(person_path):
            raise FileNotFoundError(f"Person model not found at {person_path}")
        self.model = YOLO(person_path)
        if self.device == "cuda":
            try:
                self.model.to("cuda")
            except Exception:
                pass
        self._infer_lock = threading.Lock()
        logger.info(f"PersonEngine loaded on {self.device.upper()} from {person_path}")

    @classmethod
    def get_instance(cls) -> "LitePersonEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def predict_persons(self, frame: np.ndarray):
        with self._infer_lock:
            return self.model.predict(
                frame,
                device=self.device,
                classes=[0],
                conf=PERSON_TRACK_CONF,
                iou=NMS_IOU_THRESHOLD,
                imgsz=640,
                verbose=False,
            )[0]


class SingleCameraWorker:
    """Self-contained single-camera capture + PPE + Face Recognition worker."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = dict(cfg)
        self.camera_id = str(self.cfg.get("camera_id") or "CAM-01")
        self.person_engine = LitePersonEngine.get_instance()
        self.device = self.person_engine.device

        self.face_engine = LiteFaceEngine.get_instance()
        self.ppe_engine = LitePPEEngine.get_instance()
        self.reload_gallery()

        self.tracker = self._new_tracker()
        self.is_running = False
        self.status = "connecting"
        self.last_error = ""
        self.connected_password = ""
        self.auth_note = ""
        self.read_fps = 0.0
        self.ai_fps = 0.0
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_jpeg: Optional[bytes] = None
        self._frame_lock = threading.Lock()
        self._cap_thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None
        self._restart_cap = threading.Event()

        # Per-track runtime state
        self.frame_id = 0
        self.cached_boxes: List[Tuple[np.ndarray, int]] = []
        self.track_person_conf: Dict[int, float] = {}
        self.track_positions: Dict[int, List[Tuple[int, int, float]]] = {}
        self.track_last_seen: Dict[int, float] = {}
        self.track_human_confirmed: set[int] = set()
        self.track_identities: Dict[int, dict] = {}
        self.track_face_first_seen: Dict[int, float] = {}
        self.track_last_face_scan: Dict[int, float] = {}
        self.track_unregistered_alert_time: Dict[int, float] = {}
        self.track_face_logged: Dict[int, float] = {}
        self.track_ppe: Dict[int, dict] = {}
        self.track_ppe_streak: Dict[int, int] = {}
        self.track_ppe_alert_time: Dict[int, float] = {}
        self.last_visitor_alert_time = 0.0

    @staticmethod
    def _new_tracker() -> BYTETracker:
        args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=0.30,
            track_low_thresh=0.12,
            new_track_thresh=0.35,
            track_buffer=45,
            match_thresh=0.85,
            fuse_score=True,
            with_reid=False,
        )
        return BYTETracker(args=args)

    def reload_gallery(self) -> None:
        self.face_engine.sync_gallery(db.list_enrolled_faces(include_embeddings=True))

    def update_config(self, new_cfg: Dict[str, Any]) -> None:
        old_url = build_rtsp_url(self.cfg)
        self.cfg = dict(new_cfg)
        new_url = build_rtsp_url(self.cfg)
        if old_url != new_url:
            self.status = "connecting"
            self.last_error = ""
            self.connected_password = ""
            self.auth_note = ""
            self.read_fps = 0.0
            self.ai_fps = 0.0
            self.cached_boxes = []
            self.tracker = self._new_tracker()
            with self._frame_lock:
                self.latest_frame = None
            self._emit_placeholder(f"Switching & connecting to {self.cfg.get('camera_name') or self.cfg.get('camera_ip')}...")
            self._restart_cap.set()

    def start(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self._cap_thread = threading.Thread(target=self._capture_loop, daemon=True, name="ecavo-capture")
        self._ai_thread = threading.Thread(target=self._ai_loop, daemon=True, name="ecavo-ai")
        self._cap_thread.start()
        self._ai_thread.start()

    def stop(self) -> None:
        self.is_running = False
        self._restart_cap.set()

    @staticmethod
    def _probe_tcp(ip: str, port: int, timeout: float = 2.5) -> Tuple[bool, str]:
        try:
            with socket.create_connection((ip, port), timeout=timeout):
                return True, ""
        except socket.timeout:
            return False, f"TCP timeout: {ip}:{port} unreachable (check IP, Wi-Fi, or camera power)"
        except ConnectionRefusedError:
            return False, f"Connection refused on {ip}:{port} (RTSP disabled or wrong port)"
        except OSError as exc:
            return False, f"Network unreachable to {ip}:{port} ({exc.strerror or exc})"

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        src_str = build_rtsp_url(self.cfg)
        src: Any = int(src_str) if src_str.isdigit() else src_str
        if isinstance(src, str) and src.startswith("rtsp"):
            parsed = urllib.parse.urlsplit(src)
            host = parsed.hostname or str(self.cfg.get("camera_ip") or "192.168.2.34")
            port = int(parsed.port or self.cfg.get("rtsp_port") or 554)
            ok_tcp, tcp_err = self._probe_tcp(host, port, timeout=2.5)
            if not ok_tcp:
                self.last_error = tcp_err
                logger.warning(tcp_err)
                return None

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if isinstance(src, str) and src.startswith("rtsp") else cv2.VideoCapture(src)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.last_error = ""
            if isinstance(src, str) and src.startswith("rtsp"):
                pwd = str(self.cfg.get("rtsp_password") or "")
                user = str(self.cfg.get("rtsp_username") or "admin")
                self.connected_password = pwd
                self.auth_note = f"Auth: {user} / {pwd}" if pwd else ""
            return cap
        if cap is not None:
            cap.release()

        # Fallback password & substream (subtype=1) auto-probe for CP Plus / NVR
        if isinstance(src, str) and src.startswith("rtsp") and not str(self.cfg.get("rtsp_url_override") or "").strip():
            cur_pwd = str(self.cfg.get("rtsp_password") or "")
            cur_path = str(self.cfg.get("rtsp_path") or "/cam/realmonitor?channel=1&subtype=0")
            user = str(self.cfg.get("rtsp_username") or "admin")
            pwds = [p for p in (cur_pwd, "Ecavo@123", "Admin@123") if p]
            # Deduplicate preserving order
            pwds = list(dict.fromkeys(pwds))
            paths = [cur_path]
            if "subtype=0" in cur_path:
                paths.append(cur_path.replace("subtype=0", "subtype=1"))
            elif "Streaming/Channels/" in cur_path:
                if cur_path.endswith("01"):
                    paths.append(cur_path[:-2] + "02")
                elif cur_path.endswith("02"):
                    paths.append(cur_path[:-2] + "01")
            if parsed.hostname == "192.168.2.201" and "/Streaming/Channels/" not in cur_path:
                paths.extend(["/Streaming/Channels/102", "/Streaming/Channels/101"])

            for try_path in paths:
                for fb_pwd in pwds:
                    if try_path == cur_path and fb_pwd == cur_pwd:
                        continue
                    fb_cfg = {**self.cfg, "rtsp_password": fb_pwd, "rtsp_path": try_path}
                    fb_src = build_rtsp_url(fb_cfg)
                    fb_cap = cv2.VideoCapture(fb_src, cv2.CAP_FFMPEG)
                    if fb_cap is not None and fb_cap.isOpened():
                        fb_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        self.cfg["rtsp_password"] = fb_pwd
                        self.cfg["rtsp_path"] = try_path
                        self.last_error = ""
                        self.connected_password = fb_pwd
                        self.auth_note = f"Auth: {user} / {fb_pwd}"
                        logger.info(f"[{self.camera_id}] Connected using ({user} / {fb_pwd}, {try_path})")
                        return fb_cap
                    if fb_cap is not None:
                        fb_cap.release()

        if isinstance(src, str) and src.startswith("rtsp"):
            self.last_error = "TCP reachable, but RTSP failed (tried Admin@123 & Ecavo@123; check RTSP path or stream limit)"
        else:
            self.last_error = f"Failed to open video source: {src_str}"
        logger.warning(self.last_error)
        return None

    def _capture_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        fps_t0, fps_n = time.time(), 0
        while self.is_running:
            if self._restart_cap.is_set():
                self._restart_cap.clear()
                with self._frame_lock:
                    self.latest_frame = None
                if cap is not None:
                    cap.release()
                    cap = None

            if cap is None:
                self.status = "connecting"
                with self._frame_lock:
                    self.latest_frame = None
                if not self.last_error:
                    self._emit_placeholder(f"Connecting to {self.cfg.get('camera_name') or self.cfg.get('camera_ip', '192.168.2.34')}...")
                cap = self._open_capture()
                if cap is None:
                    self.status = "offline"
                    self.read_fps = 0.0
                    self.ai_fps = 0.0
                    if self.last_error:
                        self._emit_placeholder(self.last_error)
                    wait_s = 12.0 if "RTSP failed" in self.last_error else 4.0
                    self._restart_cap.wait(timeout=wait_s)
                    continue
                self.status = "online"

            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                cap = None
                self.status = "offline"
                self.read_fps = 0.0
                with self._frame_lock:
                    self.latest_frame = None
                self.last_error = "RTSP stream dropped or timed out while reading frames"
                self._emit_placeholder(self.last_error)
                time.sleep(1.5)
                continue

            self.status = "online"
            with self._frame_lock:
                self.latest_frame = frame
            fps_n += 1
            now = time.time()
            if now - fps_t0 >= 1.0:
                self.read_fps = round(fps_n / (now - fps_t0), 1)
                fps_n, fps_t0 = 0, now

        if cap is not None:
            cap.release()

    def _emit_placeholder(self, msg: str) -> None:
        canvas = np.zeros((540, 960, 3), dtype=np.uint8)
        canvas[:] = (22, 26, 35)
        cv2.putText(canvas, "ECAVO LITE - SINGLE CAMERA AI", (40, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (56, 189, 248), 2, cv2.LINE_AA)
        words = str(msg).split()
        lines: List[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if len(cand) > 62 and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
        y = 260
        for line in lines[:3]:
            cv2.putText(canvas, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (226, 232, 240), 1, cv2.LINE_AA)
            y += 32
        cv2.putText(canvas, f"Target IP: {self.cfg.get('camera_ip', '192.168.2.34')}", (40, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (148, 163, 184), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.latest_jpeg = buf.tobytes()

    def _ai_loop(self) -> None:
        while self.is_running:
            with self._frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()
            if frame is None:
                time.sleep(0.1)
                continue

            t0 = time.time()
            try:
                annotated = self.process_single_frame(frame)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    self.latest_jpeg = buf.tobytes()
            except Exception as exc:
                logger.error(f"AI loop error: {exc}")

            elapsed = time.time() - t0
            self.ai_fps = round(1.0 / max(0.01, elapsed), 1)
            target_interval = 1.0 / max(1.0, float(self.cfg.get("ai_fps", 6.0)))
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)

    def _is_confirmed_human(self, tid: int, box: np.ndarray, fw: int, fh: int) -> bool:
        if tid in self.track_human_confirmed:
            return True
        if has_valid_human_face(self.track_identities.get(tid)):
            self.track_human_confirmed.add(tid)
            return True
        pts = self.track_positions.get(tid, [])
        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        if len(pts) >= 4:
            disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            if disp >= max(35.0, bh * 0.40):
                self.track_human_confirmed.add(tid)
                return True
        if self.track_person_conf.get(tid, 0.0) >= 0.62 and bh >= max(85.0, fh * 0.095) and bw >= max(34.0, fw * 0.028):
            self.track_human_confirmed.add(tid)
            return True
        return False

    def process_single_frame(self, frame: np.ndarray) -> np.ndarray:
        """Runs person tracking, Face Recognition, and PPE check on one frame and returns annotated frame."""
        self.frame_id += 1
        now = time.time()
        h, w = frame.shape[:2]

        res = self.person_engine.predict_persons(frame)

        valid_boxes: List[Tuple[np.ndarray, int]] = []
        if res.boxes is not None:
            tracks = self.tracker.update(res.boxes.cpu().numpy(), frame)
            if tracks is not None and len(tracks) > 0:
                for trk in tracks:
                    box = np.asarray(trk[:4], dtype=np.float32)
                    tid = int(trk[4])
                    conf = float(trk[5])
                    if int(trk[6]) != 0:
                        continue
                    if is_valid_human_box(box, conf, w, h, is_confirmed_track=(tid in self.track_human_confirmed)):
                        valid_boxes.append((box, tid))
                        self.track_person_conf[tid] = round(conf, 3)
                        self.track_last_seen[tid] = now
                        cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
                        pts = self.track_positions.setdefault(tid, [])
                        pts.append((cx, cy, now))
                        if len(pts) > 25:
                            pts.pop(0)
        self.cached_boxes = valid_boxes

        face_enabled = bool(self.cfg.get("face_enabled", True))
        ppe_enabled = bool(self.cfg.get("ppe_enabled", True))
        req_ppe = list(self.cfg.get("required_ppe_items") or ALL_PPE_CLASSES)

        # 1. Face Recognition + Unauthorized Person alerts
        if face_enabled:
            for p_box, p_tid in valid_boxes:
                if p_tid not in self.track_face_first_seen:
                    self.track_face_first_seen[p_tid] = now
                cached = self.track_identities.get(p_tid)
                interval = 4.0 if (cached and cached.get("matched")) else 0.50
                if now - self.track_last_face_scan.get(p_tid, 0.0) >= interval:
                    self.track_last_face_scan[p_tid] = now
                    f_res = self.face_engine.process_person_face(frame, p_box)
                    if f_res:
                        if cached and cached.get("matched") and not f_res.get("matched"):
                            if f_res.get("face_box"):
                                cached["face_box"] = f_res["face_box"]
                        else:
                            self.track_identities[p_tid] = f_res

                cur_id = self.track_identities.get(p_tid)
                px1, py1, px2, py2 = [max(0, int(v)) for v in p_box[:4]]
                crop = frame[py1:min(h, py2), px1:min(w, px2)]

                if cur_id and cur_id.get("matched"):
                    if now - self.track_face_logged.get(p_tid, 0.0) >= 45.0:
                        self.track_face_logged[p_tid] = now
                        db.record_face_event(
                            person_name=cur_id["name"],
                            role=cur_id["role"],
                            matched=True,
                            confidence=cur_id["confidence"],
                            crop_frame=crop,
                        )
                        if cur_id.get("role") == "blacklist" and (now - self.track_unregistered_alert_time.get(p_tid, 0.0) >= FACE_ALERT_COOLDOWN_SECONDS):
                            self.track_unregistered_alert_time[p_tid] = now
                            db.create_alert(
                                alert_type="blacklist",
                                severity="critical",
                                description=f"BLACKLISTED PERSON detected on {self.cfg.get('camera_name')}: {cur_id['name']}",
                                person_name=cur_id["name"],
                                confidence=cur_id["confidence"],
                                crop_frame=crop,
                                full_frame=frame,
                            )
                elif (
                    cur_id
                    and not cur_id.get("matched")
                    and (now - self.track_face_first_seen[p_tid] >= 3.5)
                    and has_valid_human_face(cur_id)
                ):
                    if (
                        now - self.track_unregistered_alert_time.get(p_tid, 0.0) >= FACE_ALERT_COOLDOWN_SECONDS
                        and now - self.last_visitor_alert_time >= 30.0
                    ):
                        self.track_unregistered_alert_time[p_tid] = now
                        self.last_visitor_alert_time = now
                        db.record_face_event(
                            person_name=f"Unknown Visitor #{p_tid}",
                            role="visitor",
                            matched=False,
                            confidence=cur_id.get("det_score", 0.0),
                            crop_frame=crop,
                        )
                        db.create_alert(
                            alert_type="unregistered",
                            severity="medium",
                            description=f"UNAUTHORIZED PERSON on {self.cfg.get('camera_name')}: Unknown individual (Visitor #{p_tid}) not in face library.",
                            person_name=f"Visitor #{p_tid}",
                            confidence=cur_id.get("det_score", 0.0),
                            crop_frame=crop,
                            full_frame=frame,
                        )

        # 2. PPE Kit Compliance
        if ppe_enabled and len(req_ppe) > 0:
            for p_box, p_tid in valid_boxes:
                if not self._is_confirmed_human(p_tid, p_box, w, h):
                    continue
                if (self.frame_id + p_tid) % 3 == 0 or p_tid not in self.track_ppe:
                    px1, py1, px2, py2 = [max(0, int(v)) for v in p_box[:4]]
                    crop = frame[py1:min(h, py2), px1:min(w, px2)]
                    comp = self.ppe_engine.check_compliance(crop, required_items=req_ppe)
                    self.track_ppe[p_tid] = comp
                    if not comp["compliant"]:
                        streak = self.track_ppe_streak.get(p_tid, 0) + 1
                        self.track_ppe_streak[p_tid] = streak
                        if streak >= PPE_VIOLATION_CONFIRM_STREAK and (now - self.track_ppe_alert_time.get(p_tid, 0.0) >= PPE_ALERT_COOLDOWN_SECONDS):
                            self.track_ppe_alert_time[p_tid] = now
                            ident = self.track_identities.get(p_tid)
                            p_label = ident["name"] if (ident and ident.get("matched")) else f"Person #{p_tid}"
                            missing_txt = ", ".join(m.replace("_", " ").upper() for m in comp["missing"])
                            db.create_alert(
                                alert_type="ppe_violation",
                                severity="high",
                                description=f"PPE VIOLATION on {self.cfg.get('camera_name')}: {p_label} missing {missing_txt}.",
                                person_name=p_label,
                                missing_items=comp["missing"],
                                confidence=self.track_person_conf.get(p_tid, 0.0),
                                crop_frame=crop,
                                full_frame=frame,
                            )
                    else:
                        self.track_ppe_streak[p_tid] = 0

        # Cleanup stale tracks (> 15s unseen)
        for tid in [t for t, ts in self.track_last_seen.items() if now - ts > 15.0]:
            for d in (
                self.track_last_seen,
                self.track_person_conf,
                self.track_positions,
                self.track_identities,
                self.track_face_first_seen,
                self.track_last_face_scan,
                self.track_unregistered_alert_time,
                self.track_face_logged,
                self.track_ppe,
                self.track_ppe_streak,
                self.track_ppe_alert_time,
            ):
                d.pop(tid, None)
            self.track_human_confirmed.discard(tid)

        # 3. Render live overlays
        annotated = frame.copy()
        for p_box, p_tid in valid_boxes:
            px1, py1, px2, py2 = [int(v) for v in p_box[:4]]
            ident = self.track_identities.get(p_tid) if face_enabled else None
            is_matched = bool(ident and ident.get("matched"))
            is_confirmed = self._is_confirmed_human(p_tid, p_box, w, h)
            first_seen = self.track_face_first_seen.get(p_tid)
            in_grace = (first_seen is None) or ((now - first_seen) < 3.5)
            if not is_matched and not is_confirmed and not in_grace:
                continue

            ppe_info = self.track_ppe.get(p_tid) if (ppe_enabled and len(req_ppe) > 0) else None
            if ppe_info:
                self.ppe_engine.render_overlay(annotated, [px1, py1, px2, py2], ppe_info)
            else:
                col = (0, 230, 118) if is_matched else (0, 140, 255)
                cv2.rectangle(annotated, (px1, py1), (px2, py2), col, 2, cv2.LINE_AA)

            if face_enabled:
                self._draw_face_badge(annotated, [px1, py1, px2, py2], ident or {}, p_tid, in_grace)

        return annotated

    @staticmethod
    def _draw_face_badge(img: np.ndarray, p_box: List[int], ident: dict, tid: int, in_grace: bool) -> None:
        px1, py1, px2, py2 = p_box
        fbox = ident.get("face_box")
        matched = bool(ident.get("matched"))
        role = str(ident.get("role", "visitor")).lower()
        if fbox and len(fbox) == 4:
            fx1, fy1, fx2, fy2 = [int(v) for v in fbox]
            col = (0, 0, 255) if role == "blacklist" else ((0, 230, 118) if matched else (0, 215, 255))
            cv2.rectangle(img, (fx1, fy1), (fx2, fy2), col, 2, cv2.LINE_AA)

        if matched:
            pct = int(min(99, max(50, ident.get("confidence", 0.0) * 100)))
            lbl = f"BLACKLIST: {ident['name']} ({pct}%)" if role == "blacklist" else f"AUTHORIZED: {ident['name']} ({pct}%)"
            bg, border = ((15, 15, 140), (0, 0, 255)) if role == "blacklist" else ((10, 45, 15), (0, 230, 118))
        elif in_grace:
            lbl = f"IDENTIFYING: Person #{tid}"
            bg, border = (30, 41, 59), (212, 182, 6)
        else:
            lbl = f"UNAUTHORIZED: Visitor #{tid}"
            bg, border = (15, 15, 45), (0, 69, 255)

        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        by1 = min(img.shape[0] - th - 10, py2 + 4) if py1 < 35 else py1 + 4
        bx1 = max(6, min(img.shape[1] - tw - 16, px1))
        cv2.rectangle(img, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), bg, -1)
        cv2.rectangle(img, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), border, 1, cv2.LINE_AA)
        cv2.putText(img, lbl, (bx1 + 5, by1 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
