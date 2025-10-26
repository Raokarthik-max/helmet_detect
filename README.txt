# Helmet Detection — YOLO + Streamlit

A Streamlit application for real-time helmet / PPE detection using Ultralytics YOLOv8 with ByteTrack person tracking and optional email alerts.

This repository includes:
- `app.py` — main Streamlit app, model loading, UI and processing pipelines
- `alerts.py` — thread-safe SMTP email alerter and "no-helmet" alert logic
- `best.pt` — YOLOv8 model checkpoint 

Highlights
- Webcam (WebRTC), local video file, and URL/RTSP streaming support
- Person tracking (ByteTrack) with stable IDs drawn near persons
- PPE metrics (Helmet vs No Helmet) with a compact single-line compliance status
- Optional email alerts when "No Helmet" persists for N consecutive frames (cooldown supported)
- Save annotated MP4 and detections CSV for files and streams
- Uses half precision automatically on CUDA when available

Quick start (best.pt already included)
1. Create & activate a virtual environment (recommended)
   - macOS / Linux:
     ```
     python -m venv .venv
     source .venv/bin/activate
     ```
   - Windows (PowerShell):
     ```
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

2. Install dependencies (adjust torch install for CPU vs GPU)
   CPU-only example:
   ```
   pip install ultralytics opencv-python numpy pandas streamlit streamlit-webrtc supervision
   ```
   GPU example (install matching PyTorch from https://pytorch.org/ then):
   ```
   pip install ultralytics opencv-python numpy pandas streamlit streamlit-webrtc supervision
   ```

3. Run the app
   ```
   streamlit run app.py
   ```
   Open the provided URL (typically http://localhost:8501).

Model file note
- The repository already contains `best.pt`. The app's default sidebar model path is `best.pt`, so no additional model upload is required to get started.
- If you want to use a different model, update the "Model .pt path" field in the sidebar to the relative or absolute path of your .pt file.

Sidebar / UI summary
- Model .pt path — default `best.pt` (present in repo).
- Use GPU (CUDA) if available — app detects torch + CUDA and will use fp16 when available.
- Inference params — confidence, IoU, image size, max detections, agnostic NMS, label overlay, line width.
- Email Alerts — enable SMTP, set host/port/user/pass/from/to, cooldown, min consecutive frames before alert, attach snapshot option.
  - Prefer storing credentials in Streamlit secrets (see below).
- Source — choose from "Webcam (Browser)", "Video file", or "URL/RTSP".
  - Webcam uses streamlit-webrtc (click Start and allow camera access).
  - Video file supports annotated video and CSV export.
  - URL/RTSP supports IP camera or remote stream URLs.

Streamlit secrets example (do NOT commit real credentials)
Create `.streamlit/secrets.toml` locally or configure on Streamlit Cloud:
```toml
SMTP_HOST = "smtp.example.com"
SMTP_PORT = "587"
SMTP_USER = "you@example.com"
SMTP_PASS = "APP_PASSWORD"
ALERT_FROM = "you@example.com"
ALERT_TO = "recipient@example.com"
ALERT_SUBJECT_PREFIX = "PPE Alert"
ALERT_COOLDOWN_SEC = "60"
ALERT_MIN_CONSEC = "5"
```

Configuration tips
- If alerts are enabled, ensure `ALERT_TO` contains at least one recipient.
- For Gmail, use an App Password if 2FA is enabled.

Performance tips
- Use a CUDA-enabled machine with a matching torch build for best FPS.
- Reduce YOLO image size (e.g., 320/416) and/or reduce "Target width" for webcam to improve throughput.
- For video/RTSP processing, enable frame skipping to process every Nth frame.
- WebRTC transformer drops backlog and processes only the latest frame to reduce latency.

Troubleshooting
- "Model file not found": `best.pt` is included, but if you changed the path, ensure the sidebar path is correct.
- Camera access denied: allow camera permissions in the browser and use a secure context (localhost or HTTPS).
- Low FPS: enable GPU, reduce image size or target width, reduce camera FPS, or enable frame skip.
- RTSP issues: verify URL with VLC/ffplay, check network, and ensure OpenCV supports the required codecs.
- Email fails: test SMTP settings with the sidebar "Send test email" button and check Streamlit logs. Do NOT print secrets in logs.

Development & deployment
- Consider adding a `requirements.txt` and a `Dockerfile` for reproducible environments and containerized deployment.
- Add logging (recommended) to capture SMTP or model load errors during runtime.
- Avoid committing large, sensitive model files to public repositories. If this repo will be public, consider using a model-hosting service or .gitignore and an external storage solution instead.

Notes about label mapping
- The app normalizes class names and keeps these PPE-related classes: hardhat/helmet, mask/no-mask, no safety vest, person, safety vest.
- Unwanted classes such as `vehicle`, `Safety Cone`, and `machinery` are removed by default. If your model uses different labels, update label normalization logic in `app.py`.

Files of interest
- `app.py` — core app and UI
- `alerts.py` — EmailAlerter and NoHelmetAlertLogic
- `best.pt` — included model checkpoint (default)




