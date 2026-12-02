# Ecavo Lite — Standalone Single-Camera PPE Kit & Face Recognition

Self-contained, single-process deployment for **1 camera (`192.168.2.34`)** running **PPE Kit Compliance** and **Face Recognition (Unauthorized Person)**.

- **100% standalone** — all models (`./models/`), SQLite database (`./data/ecavo_lite.db`), config (`./data/config.json`), and Web UI (`./static/index.html`) live inside this repository with zero external dependencies (no MongoDB, no Node.js, no Redis).
- Ships lightweight models (`yolo11s.pt`, `ppe_yolov8n.pt`, `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` — ~64 MB total, all under GitHub's 100 MB file limit).

---

## Push to Your New GitHub Repo

```bash
cd ecavo-lite
git init
git add .
git commit -m "feat: initial standalone ecavo-lite"
git branch -M main
git remote add origin https://github.com/<your-username>/<new-repo-name>.git
git push -u origin main
```

---

## Clone & Run on Target PC

```bash
git clone https://github.com/<your-username>/<new-repo-name>.git
cd <new-repo-name>

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open **`http://localhost:8000`** in your browser:
1. Click **Camera Settings** to set the RTSP username, password, and stream path for **`192.168.2.34`** (or test locally first by entering `0` in **Full RTSP / Video / Webcam Override**).
2. Open **Face Library & Logs** to enroll authorized staff (upload photo or capture from the live camera).
3. In **Live Monitor**, choose required PPE items (`Helmet`, `Vest`, `Goggles`, `Mask`, `Gloves`, `Safety Shoe`) and monitor alerts in the **Alerts** tab.
