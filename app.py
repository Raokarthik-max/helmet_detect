import os
import re
import time
import tempfile
import collections
import threading
from typing import Dict, Optional, Tuple, List

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# Optional torch import for CUDA detection and perf flags
try:
    import torch
    try:
        torch.backends.cudnn.benchmark = True  # optimize conv algos for fixed input sizes
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")  # PyTorch 2.x
    except Exception:
        pass
except Exception:
    torch = None

# Tracking utilities (ByteTrack)
import supervision as sv  # pip install supervision

# For webcam streaming via browser
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    RTCConfiguration,
    VideoTransformerBase,
)

from alerts import EmailAlerter, NoHelmetAlertLogic

st.set_page_config(page_title="Helmet Detection (YOLO + Streamlit)", layout="wide")


# ---------------------------
# Utilities
# ---------------------------

def load_device(use_gpu: bool) -> str:
    if use_gpu and torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


@st.cache_resource(show_spinner=False)
def get_model(model_path: str, device: str = "cpu") -> YOLO:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = YOLO(model_path)
    model.to(device)
    # Try to fuse Conv+BN for a small speed-up (safe no-op if unsupported)
    try:
        model.fuse()
    except Exception:
        pass
    # Optional warmup (helps stabilize FPS on CUDA)
    try:
        if device.startswith("cuda"):
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            model(dummy, conf=0.25, iou=0.45, imgsz=640, verbose=False, half=True)
    except Exception:
        pass
    return model


def _normalize_label(name: str) -> str:
    # lower, replace hyphens/underscores with space, collapse whitespace
    s = re.sub(r"[-_]+", " ", name.strip().lower())
    s = re.sub(r"\s+", " ", s)
    return s


def get_allowed_class_ids(names: Dict[int, str]) -> Tuple[List[int], Optional[int]]:
    """
    Build the list of class IDs to KEEP and identify the 'person' class id.
    Provided classes:
      Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle
    REMOVE: vehicle, Safety Cone, machinery.
    KEEP: hardhat, mask, no hardhat, no mask, no safety vest, person, safety vest
    """
    keep_normalized = {
        "hardhat",
        "mask",
        "no hardhat",
        "no mask",
        "no safety vest",
        "person",
        "safety vest",
    }
    allowed_ids = []
    person_id = None
    for cls_id, name in names.items():
        norm = _normalize_label(name)
        if norm in keep_normalized:
            allowed_ids.append(int(cls_id))
            if norm == "person":
                person_id = int(cls_id)
    return allowed_ids, person_id


def get_class_colors(names: Dict[int, str]) -> Dict[int, Tuple[int, int, int]]:
    rng = np.random.default_rng(42)
    return {i: tuple(int(c) for c in rng.integers(0, 255, size=3)) for i in names.keys()}


def draw_class_legend(img_bgr: np.ndarray, names: Dict[int, str], counts: Dict[int, int], colors: Dict[int, Tuple[int, int, int]], start_xy=(10, 70)) -> np.ndarray:
    x, y = start_xy
    for cls_id, cls_name in names.items():
        count = counts.get(cls_id, 0)
        color = colors.get(cls_id, (255, 255, 255))
        cv2.putText(
            img_bgr,
            f"{cls_name}: {count}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 22
    return img_bgr


def compute_counts(res) -> collections.Counter:
    if res.boxes is None or len(res.boxes) == 0:
        return collections.Counter()
    cls_ids = res.boxes.cls
    try:
        cls_ids = cls_ids.cpu().numpy().astype(int)
    except Exception:
        cls_ids = np.array([], dtype=int)
    return collections.Counter(cls_ids)


# Small no-op context manager for CPU-only case when torch is missing
from contextlib import contextmanager
@contextmanager
def nullcontext():
    yield


def ppe_status_line(helmet_cnt: int, no_helmet_cnt: int, compliance: float) -> str:
    # Single-line, non-wrapping status bar
    return (
        f"<div style='white-space:nowrap; font-size:1rem; font-weight:600; "
        f"padding:6px 10px; border-radius:6px; background:rgba(125,125,125,0.12);'>"
        f"Helmet: <span style='color:#22c55e'>{helmet_cnt}</span> | "
        f"No helmet: <span style='color:#ef4444'>{no_helmet_cnt}</span> | "
        f"Compliance: <span style='color:#eab308'>{compliance:.1f}%</span>"
        f"</div>"
    )


def annotate_infer_with_tracking(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    max_det: int,
    agnostic_nms: bool,
    show_labels: bool,
    line_width: int,
    classes_filter_ids: Optional[List[int]],
    tracker: Optional["sv.ByteTrack"],
    class_colors: Dict[int, Tuple[int, int, int]],
    person_id: Optional[int],
):
    """
    - Runs YOLO with class filtering (removing vehicle/cone/machinery).
    - Draws regular boxes/labels with Ultralytics.
    - Tracks Person only with ByteTrack and overlays a stable ID near each person box.
    - Returns annotated image, result, and per-class counts.
    """
    with torch.inference_mode() if torch is not None else nullcontext():
        kwargs = dict(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
            half=(device.startswith("cuda")),
            agnostic_nms=agnostic_nms,
            max_det=max_det,
        )
        if classes_filter_ids is not None and len(classes_filter_ids) > 0:
            kwargs["classes"] = classes_filter_ids

        results = model(frame_bgr, **kwargs)

    res = results[0]
    # Draw standard annotated frame
    try:
        annotated_bgr = res.plot(labels=show_labels, line_width=line_width)
    except Exception:
        annotated_bgr = res.plot(labels=show_labels)

    # Per-class counts (after filtering)
    counts = compute_counts(res)

    # Person tracking overlay (IDs)
    if tracker is not None and person_id is not None and res.boxes is not None and len(res.boxes) > 0:
        detections = sv.Detections.from_ultralytics(res)
        if len(detections) > 0:
            mask_person = detections.class_id == person_id
            person_dets = detections[mask_person]
            if len(person_dets) > 0:
                tracks = tracker.update_with_detections(person_dets)
                # Draw ID near each person's box
                if hasattr(tracks, "xyxy") and hasattr(tracks, "tracker_id"):
                    for i in range(len(tracks)):
                        x1, y1, x2, y2 = tracks.xyxy[i].astype(int)
                        tid = tracks.tracker_id[i]
                        color = class_colors.get(person_id, (0, 255, 0))
                        cv2.putText(
                            annotated_bgr,
                            f"ID {int(tid)}",
                            (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                            cv2.LINE_AA,
                        )

    return annotated_bgr, res, counts


def helmet_compliance(names: Dict[int, str], counts: Dict[int, int]) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    # Match common variants
    helmet_id = next((i for i, n in names.items() if _normalize_label(n) in ["helmet", "hardhat"]), None)
    no_helmet_id = next(
        (i for i, n in names.items() if _normalize_label(n) in ["no helmet", "no hardhat"]),
        None,
    )
    if helmet_id is None or no_helmet_id is None:
        return None, None, None
    total = counts.get(helmet_id, 0) + counts.get(no_helmet_id, 0)
    compliance = (100.0 * counts.get(helmet_id, 0) / total) if total > 0 else None
    return helmet_id, no_helmet_id, compliance


def compute_helmet_metrics(names: Dict[int, str], counts: Dict[int, int]) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[float]]:
    helmet_id, no_helmet_id, compliance = helmet_compliance(names, counts)
    helmet_cnt = counts.get(helmet_id, 0) if helmet_id is not None else None
    no_helmet_cnt = counts.get(no_helmet_id, 0) if no_helmet_id is not None else None
    return helmet_id, no_helmet_id, helmet_cnt, no_helmet_cnt, compliance


# ---------------------------
# Sidebar / UI Controls
# ---------------------------

def get_secret(name: str, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


def sidebar_controls():
    st.sidebar.header("Settings")

    # Model path
    model_path = st.sidebar.text_input("Model .pt path", value="best.pt", help="Path to your trained YOLO model (best.pt).")

    # Device
    use_gpu = st.sidebar.checkbox("Use GPU (CUDA) if available", value=False)
    device = load_device(use_gpu)
    if use_gpu and device == "cpu":
        st.sidebar.warning("CUDA not available. Running on CPU.")

    # Inference params
    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.5, 0.01)
    iou = st.sidebar.slider("IoU threshold (NMS)", 0.1, 0.95, 0.45, 0.01)
    imgsz = st.sidebar.select_slider("Image size (nearest 32)", options=[320, 384, 416, 448, 480, 512, 576, 640], value=512)
    max_det = st.sidebar.slider("Max detections", 10, 1000, 150, 10)
    agnostic_nms = st.sidebar.checkbox("Agnostic NMS", value=False)
    show_labels = st.sidebar.checkbox("Show labels on boxes", value=True)
    line_width = st.sidebar.select_slider("Box line width", options=[1, 2, 3], value=1)

    # Email alerts
    st.sidebar.markdown("---")
    st.sidebar.subheader("Email Alerts")
    enable_alerts = st.sidebar.checkbox("Enable email alerts on 'No Helmet'", value=False)

    alert_cfg = None
    if enable_alerts:
        smtp_host = st.sidebar.text_input("SMTP host", value=get_secret("SMTP_HOST", "smtp.gmail.com"))
        smtp_port = st.sidebar.number_input("SMTP port", min_value=1, max_value=65535, value=int(get_secret("SMTP_PORT", 587)))
        smtp_user = st.sidebar.text_input("SMTP username", value=get_secret("SMTP_USER", ""))
        smtp_pass = st.sidebar.text_input("SMTP password (use Streamlit secrets in prod)", value=get_secret("SMTP_PASS", ""), type="password")
        from_addr = st.sidebar.text_input("From address", value=get_secret("ALERT_FROM", smtp_user or ""))
        to_addrs_csv = st.sidebar.text_input("To addresses (comma-separated)", value=get_secret("ALERT_TO", ""))
        subject_prefix = st.sidebar.text_input("Subject prefix", value=get_secret("ALERT_SUBJECT_PREFIX", "PPE Alert"))
        cooldown_sec = st.sidebar.number_input("Cooldown (seconds)", min_value=5, max_value=3600, value=int(get_secret("ALERT_COOLDOWN_SEC", 60)))
        min_consec = st.sidebar.number_input("Min consecutive frames", min_value=1, max_value=120, value=int(get_secret("ALERT_MIN_CONSEC", 5)))
        attach_snapshot = st.sidebar.checkbox("Attach snapshot image", value=True)

        alert_cfg = dict(
            smtp_host=smtp_host,
            smtp_port=int(smtp_port),
            smtp_user=smtp_user,
            smtp_pass=smtp_pass,
            from_addr=from_addr,
            to_addrs=[a.strip() for a in to_addrs_csv.split(",") if a.strip()],
            subject_prefix=subject_prefix,
            cooldown_sec=int(cooldown_sec),
            attach_snapshot=attach_snapshot,
            min_consec=int(min_consec),
        )

        # Optional: test email
        if st.sidebar.button("Send test email"):
            try:
                alerter = EmailAlerter(
                    smtp_host=alert_cfg["smtp_host"],
                    smtp_port=alert_cfg["smtp_port"],
                    smtp_user=alert_cfg["smtp_user"],
                    smtp_pass=alert_cfg["smtp_pass"],
                    from_addr=alert_cfg["from_addr"],
                    to_addrs=alert_cfg["to_addrs"],
                    subject_prefix=alert_cfg["subject_prefix"],
                    cooldown_sec=0,
                    attach_snapshot=False,
                )
                ok = alerter.send_alert("Test", "Test email from PPE app.")
                st.sidebar.success("Test email sent." if ok else "Test email failed (check SMTP settings).")
            except Exception as e:
                st.sidebar.error(f"Test email error: {e}")

    # Source selection
    st.sidebar.markdown("---")
    source = st.sidebar.radio("Source", options=["Webcam (Browser)", "Video file", "URL/RTSP"], index=0)

    return {
        "model_path": model_path,
        "device": device,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "max_det": max_det,
        "agnostic_nms": agnostic_nms,
        "show_labels": show_labels,
        "line_width": line_width,
        "source": source,
        "enable_alerts": enable_alerts,
        "alert_cfg": alert_cfg,
    }


# ---------------------------
# Video File Processing (with PPE single-line + tracking IDs + Email alerts)
# ---------------------------

def run_video_file(cfg):
    st.subheader("Video File")
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if not uploaded_file:
        st.info("Please upload a video file.")
        return

    # PPE single-line placeholder
    ppe_line = st.empty()

    frame_skip = st.slider("Frame skip (process every Nth frame)", 0, 10, 0)
    show_fps = st.checkbox("Show processing FPS overlay", value=True)
    save_video = st.checkbox("Save annotated MP4", value=False)
    save_csv = st.checkbox("Save detections CSV", value=False)

    # Save uploaded video to a temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1])
    tfile.write(uploaded_file.read())
    tfile.flush()

    cap = cv2.VideoCapture(tfile.name)
    if not cap.isOpened():
        st.error("Failed to open the uploaded video.")
        try:
            os.unlink(tfile.name)
        except Exception:
            pass
        return

    try:
        model = get_model(cfg["model_path"], cfg["device"])
    except FileNotFoundError as e:
        st.error(str(e))
        cap.release()
        os.unlink(tfile.name)
        return

    # Compute allowed classes and person ID up-front from model.names
    model_names = getattr(model, "names", None) or getattr(getattr(model, "model", None), "names", None) or {}
    allowed_ids, person_id = get_allowed_class_ids(model_names)

    # Email alerts setup
    alerter = None
    alert_logic = None
    if cfg["enable_alerts"] and cfg["alert_cfg"]:
        ac = cfg["alert_cfg"]
        alerter = EmailAlerter(
            smtp_host=ac["smtp_host"],
            smtp_port=ac["smtp_port"],
            smtp_user=ac["smtp_user"],
            smtp_pass=ac["smtp_pass"],
            from_addr=ac["from_addr"],
            to_addrs=ac["to_addrs"],
            subject_prefix=ac["subject_prefix"],
            cooldown_sec=ac["cooldown_sec"],
            attach_snapshot=ac["attach_snapshot"],
        )
        alert_logic = NoHelmetAlertLogic(min_consec=ac["min_consec"])

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    frames_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    cols = st.columns([3, 1])
    with cols[1]:
        st.write(f"Resolution: {w}x{h}")
        st.write(f"FPS: {fps:.2f}")
        st.write(f"Frames: {frames_total}")

    frame_placeholder = cols[0].empty()
    progress = st.progress(0.0, text="Processing video...")
    info_placeholder = st.empty()

    video_writer = None
    rows = []
    out_path = None

    if save_video:
        if w == 0 or h == 0:
            ret, fr = cap.read()
            if ret:
                h, w = fr.shape[:2]
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        video_writer = cv2.VideoWriter(out_path, fourcc, fps if fps > 0 else 25.0, (w, h))

    processed = 0
    start_time = time.time()

    class_colors = get_class_colors(model_names)
    names_cache = None
    tracker = sv.ByteTrack()  # per-run tracker for Person

    try:
        frame_idx = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_skip > 0 and (frame_idx % (frame_skip + 1)) != 0:
                frame_idx += 1
                continue

            t0 = time.time()
            annotated_bgr, res, counts = annotate_infer_with_tracking(
                model=model,
                frame_bgr=frame_bgr,
                conf=cfg["conf"],
                iou=cfg["iou"],
                imgsz=cfg["imgsz"],
                device=cfg["device"],
                max_det=cfg["max_det"],
                agnostic_nms=cfg["agnostic_nms"],
                show_labels=cfg["show_labels"],
                line_width=cfg["line_width"],
                classes_filter_ids=allowed_ids,
                tracker=tracker,
                class_colors=class_colors,
                person_id=person_id,
            )
            t1 = time.time()
            proc_fps = 1.0 / max(1e-6, (t1 - t0))

            names = res.names
            if names_cache is None:
                names_cache = names

            annotated_bgr = draw_class_legend(annotated_bgr, names, counts, class_colors)

            # PPE Compliance as single-line and overlay
            helmet_id, no_helmet_id, helmet_cnt, no_helmet_cnt, compliance = compute_helmet_metrics(names, counts)
            if compliance is not None:
                ppe_line.markdown(
                    ppe_status_line(helmet_cnt or 0, no_helmet_cnt or 0, compliance),
                    unsafe_allow_html=True,
                )
                cv2.putText(
                    annotated_bgr,
                    f"Helmet compliance: {compliance:.1f}%",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Email alert if 'no helmet' persists for min_consec frames
            if alerter and alert_logic and no_helmet_id is not None:
                has_no_helmet = counts.get(no_helmet_id, 0) > 0
                if alert_logic.update(has_no_helmet):
                    # Encode snapshot
                    snap_bytes = None
                    if cfg["alert_cfg"].get("attach_snapshot", True):
                        ok, jpg = cv2.imencode(".jpg", annotated_bgr)
                        if ok:
                            snap_bytes = jpg.tobytes()
                    subject = "No Helmet Detected"
                    body = (
                        f"No-helmet detected for >= {cfg['alert_cfg']['min_consec']} consecutive frames.\n"
                        f"Helmet: {helmet_cnt or 0} | No helmet: {no_helmet_cnt or 0} | Compliance: {compliance or 0.0:.1f}%\n"
                        f"Source: Video file ({uploaded_file.name})"
                    )
                    alerter.send_alert(subject, body, snap_bytes)

            if show_fps:
                cv2.putText(
                    annotated_bgr,
                    f"FPS: {proc_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_rgb, channels="RGB", caption=f"Frame {frame_idx}")

            if video_writer is not None:
                video_writer.write(annotated_bgr)

            if save_csv and res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, cls_id in zip(xyxy, confs, clses):
                    rows.append({
                        "frame": frame_idx,
                        "time_s": frame_idx / (fps if fps > 0 else 1.0),
                        "cls_id": int(cls_id),
                        "cls_name": names[int(cls_id)],
                        "conf": float(c),
                        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                    })

            processed += 1
            frame_idx += 1

            if frames_total > 0:
                progress.progress(min(frame_idx / frames_total, 1.0))

            info_placeholder.info(f"Processed frames: {processed} | Current FPS: {proc_fps:.1f}")

        total_time = time.time() - start_time
        overall_fps = processed / max(1e-6, total_time)
        st.success(f"Done. Processed {processed} frames in {total_time:.2f}s (avg {overall_fps:.2f} FPS).")

        if video_writer is not None:
            video_writer.release()
            with open(out_path, "rb") as f:
                st.download_button("Download annotated video", f, file_name="annotated.mp4", mime="video/mp4")

        if save_csv and rows:
            df = pd.DataFrame(rows)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download detections CSV", csv_bytes, file_name="detections.csv", mime="text/csv")

    finally:
        cap.release()
        try:
            os.unlink(tfile.name)
        except Exception:
            pass


# ---------------------------
# URL/RTSP Processing (with PPE single-line + tracking IDs + Email alerts)
# ---------------------------

def run_url_rtsp(cfg):
    st.subheader("URL / RTSP Stream")
    url = st.text_input("Enter stream URL (e.g., rtsp://..., http://..., or file path):", "")
    if not url:
        st.info("Provide a stream URL to start.")
        return

    # PPE single-line placeholder
    ppe_line = st.empty()

    frame_skip = st.slider("Frame skip (process every Nth frame)", 0, 10, 0)
    show_fps = st.checkbox("Show processing FPS overlay", value=True)
    save_video = st.checkbox("Save annotated MP4", value=False)
    save_csv = st.checkbox("Save detections CSV", value=False)
    max_frames = st.number_input("Max frames to process (0 = unlimited)", min_value=0, value=0, step=100)

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        st.error("Failed to open the stream URL.")
        return

    try:
        model = get_model(cfg["model_path"], cfg["device"])
    except FileNotFoundError as e:
        st.error(str(e))
        cap.release()
        return

    # Compute allowed classes and person ID up-front
    model_names = getattr(model, "names", None) or getattr(getattr(model, "model", None), "names", None) or {}
    allowed_ids, person_id = get_allowed_class_ids(model_names)

    # Email alerts setup
    alerter = None
    alert_logic = None
    if cfg["enable_alerts"] and cfg["alert_cfg"]:
        ac = cfg["alert_cfg"]
        alerter = EmailAlerter(
            smtp_host=ac["smtp_host"],
            smtp_port=ac["smtp_port"],
            smtp_user=ac["smtp_user"],
            smtp_pass=ac["smtp_pass"],
            from_addr=ac["from_addr"],
            to_addrs=ac["to_addrs"],
            subject_prefix=ac["subject_prefix"],
            cooldown_sec=ac["cooldown_sec"],
            attach_snapshot=ac["attach_snapshot"],
        )
        alert_logic = NoHelmetAlertLogic(min_consec=ac["min_consec"])

    ret, frame_bgr = cap.read()
    if not ret:
        st.error("Stream opened, but no frames received.")
        cap.release()
        return
    h, w = frame_bgr.shape[:2]

    frame_placeholder = st.empty()
    info_placeholder = st.empty()

    video_writer = None
    rows = []
    out_path = None
    fps_out = 25.0
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        video_writer = cv2.VideoWriter(out_path, fourcc, fps_out, (w, h))

    processed = 0
    start_time = time.time()

    class_colors = get_class_colors(model_names)
    names_cache = None
    tracker = sv.ByteTrack()

    try:
        frame_idx = 0
        while True:
            if frame_idx == 0:
                pass
            else:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

            if frame_skip > 0 and (frame_idx % (frame_skip + 1)) != 0:
                frame_idx += 1
                continue

            t0 = time.time()
            annotated_bgr, res, counts = annotate_infer_with_tracking(
                model=model,
                frame_bgr=frame_bgr,
                conf=cfg["conf"],
                iou=cfg["iou"],
                imgsz=cfg["imgsz"],
                device=cfg["device"],
                max_det=cfg["max_det"],
                agnostic_nms=cfg["agnostic_nms"],
                show_labels=cfg["show_labels"],
                line_width=cfg["line_width"],
                classes_filter_ids=allowed_ids,
                tracker=tracker,
                class_colors=class_colors,
                person_id=person_id,
            )
            t1 = time.time()
            proc_fps = 1.0 / max(1e-6, (t1 - t0))

            names = res.names
            if names_cache is None:
                names_cache = names

            annotated_bgr = draw_class_legend(annotated_bgr, names, counts, class_colors)

            # PPE Compliance as single-line and overlay
            helmet_id, no_helmet_id, helmet_cnt, no_helmet_cnt, compliance = compute_helmet_metrics(names, counts)
            if compliance is not None:
                ppe_line.markdown(
                    ppe_status_line(helmet_cnt or 0, no_helmet_cnt or 0, compliance),
                    unsafe_allow_html=True,
                )
                cv2.putText(
                    annotated_bgr,
                    f"Helmet compliance: {compliance:.1f}%",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Email alert if 'no helmet' persists for min_consec frames
            if alerter and alert_logic and no_helmet_id is not None:
                has_no_helmet = counts.get(no_helmet_id, 0) > 0
                if alert_logic.update(has_no_helmet):
                    snap_bytes = None
                    if cfg["alert_cfg"].get("attach_snapshot", True):
                        ok, jpg = cv2.imencode(".jpg", annotated_bgr)
                        if ok:
                            snap_bytes = jpg.tobytes()
                    subject = "No Helmet Detected"
                    body = (
                        f"No-helmet detected for >= {cfg['alert_cfg']['min_consec']} consecutive frames.\n"
                        f"Helmet: {helmet_cnt or 0} | No helmet: {no_helmet_cnt or 0} | Compliance: {compliance or 0.0:.1f}%\n"
                        f"Source: {url}"
                    )
                    alerter.send_alert(subject, body, snap_bytes)

            if show_fps:
                cv2.putText(
                    annotated_bgr,
                    f"FPS: {proc_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_rgb, channels="RGB", caption=f"Frame {frame_idx}")

            if video_writer is not None:
                video_writer.write(annotated_bgr)

            if save_csv and res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, cls_id in zip(xyxy, confs, clses):
                    rows.append({
                        "frame": frame_idx,
                        "cls_id": int(cls_id),
                        "cls_name": names[int(cls_id)],
                        "conf": float(c),
                        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                    })

            processed += 1
            frame_idx += 1

            info_placeholder.info(f"Processed frames: {processed} | Current FPS: {proc_fps:.1f}")

            if max_frames > 0 and processed >= max_frames:
                break

        total_time = time.time() - start_time
        overall_fps = processed / max(1e-6, total_time)
        st.success(f"Stopped. Processed {processed} frames in {total_time:.2f}s (avg {overall_fps:.2f} FPS).")

        if video_writer is not None:
            video_writer.release()
            with open(out_path, "rb") as f:
                st.download_button("Download annotated video", f, file_name="annotated_stream.mp4", mime="video/mp4")

        if save_csv and rows:
            df = pd.DataFrame(rows)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download detections CSV", csv_bytes, file_name="detections_stream.csv", mime="text/csv")

    finally:
        cap.release()


# ---------------------------
# Webcam via streamlit-webrtc (ASYNC) + tracking IDs + PPE overlay + single-line status + Email alerts
# ---------------------------

class YOLOv8AsyncTransformer(VideoTransformerBase):
    """
    Asynchronous transformer:
    - Processes only the most recent frame (drops backlog) to reduce lag.
    - Filters out vehicle / Safety Cone / machinery.
    - Tracks Person with ByteTrack and overlays ID.
    - Overlays class legend and PPE compliance.
    - Exposes last PPE metrics for a live single-line status.
    - Sends email alerts when 'no helmet' persists for N frames (cooldown respected).
    """
    def __init__(
        self,
        model_path: str,
        device: str,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        agnostic_nms: bool,
        show_labels: bool,
        line_width: int,
        target_width: int,
        show_fps: bool,
        alert_cfg: Optional[dict],
    ):
        self.model_path = model_path
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det
        self.agnostic_nms = agnostic_nms
        self.show_labels = show_labels
        self.line_width = line_width
        self.target_width = target_width
        self.show_fps = show_fps

        self._model: Optional[YOLO] = None
        self._colors: Optional[Dict[int, Tuple[int, int, int]]] = None
        self._allowed_ids: Optional[List[int]] = None
        self._person_id: Optional[int] = None

        # Email alerts
        self._alerter: Optional[EmailAlerter] = None
        self._alert_logic: Optional[NoHelmetAlertLogic] = None
        if alert_cfg:
            self._alerter = EmailAlerter(
                smtp_host=alert_cfg["smtp_host"],
                smtp_port=alert_cfg["smtp_port"],
                smtp_user=alert_cfg["smtp_user"],
                smtp_pass=alert_cfg["smtp_pass"],
                from_addr=alert_cfg["from_addr"],
                to_addrs=alert_cfg["to_addrs"],
                subject_prefix=alert_cfg["subject_prefix"],
                cooldown_sec=alert_cfg["cooldown_sec"],
                attach_snapshot=alert_cfg["attach_snapshot"],
            )
            self._alert_logic = NoHelmetAlertLogic(min_consec=alert_cfg["min_consec"])

        # Shared state
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._last_annotated: Optional[np.ndarray] = None
        self._running = True

        # Live PPE metrics
        self.last_helmet_cnt: Optional[int] = None
        self.last_no_helmet_cnt: Optional[int] = None
        self.last_compliance: Optional[float] = None

        # Tracker for person
        self._tracker = sv.ByteTrack()

        # Start worker
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    @property
    def model(self) -> YOLO:
        if self._model is None:
            self._model = get_model(self.model_path, self.device)
            names = getattr(self._model, "names", None) or getattr(getattr(self._model, "model", None), "names", None) or {}
            self._allowed_ids, self._person_id = get_allowed_class_ids(names)
            self._colors = get_class_colors(names)
        return self._model

    def _run_worker(self):
        while self._running:
            frame = None
            with self._lock:
                if self._pending_frame is not None:
                    frame = self._pending_frame
                    self._pending_frame = None  # drop older frames, keep only latest

            if frame is None:
                time.sleep(0.001)
                continue

            t0 = time.time()
            annotated_bgr, res, counts = annotate_infer_with_tracking(
                model=self.model,
                frame_bgr=frame,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                max_det=self.max_det,
                agnostic_nms=self.agnostic_nms,
                show_labels=self.show_labels,
                line_width=self.line_width,
                classes_filter_ids=self._allowed_ids,
                tracker=self._tracker,
                class_colors=self._colors or {},
                person_id=self._person_id,
            )
            t1 = time.time()
            proc_fps = 1.0 / max(1e-6, (t1 - t0))

            names = res.names

            annotated_bgr = draw_class_legend(annotated_bgr, names, counts, self._colors or {})

            # PPE compliance overlay + store live metrics
            helmet_id, no_helmet_id, helmet_cnt, no_helmet_cnt, compliance = compute_helmet_metrics(names, counts)
            if compliance is not None:
                cv2.putText(
                    annotated_bgr,
                    f"Helmet compliance: {compliance:.1f}%",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Email alert logic
            if self._alerter and self._alert_logic and no_helmet_id is not None:
                has_no_helmet = counts.get(no_helmet_id, 0) > 0
                if self._alert_logic.update(has_no_helmet):
                    snap_bytes = None
                    if self._alerter.attach_snapshot:
                        ok, jpg = cv2.imencode(".jpg", annotated_bgr)
                        if ok:
                            snap_bytes = jpg.tobytes()
                    subject = "No Helmet Detected (Webcam)"
                    body = (
                        f"No-helmet detected for >= {self._alert_logic.min_consec} consecutive frames.\n"
                        f"Helmet: {helmet_cnt or 0} | No helmet: {no_helmet_cnt or 0} | Compliance: {compliance or 0.0:.1f}%\n"
                        f"Source: Webcam (WebRTC)"
                    )
                    self._alerter.send_alert(subject, body, snap_bytes)

            if self.show_fps:
                cv2.putText(
                    annotated_bgr,
                    f"Inference FPS: {proc_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            with self._lock:
                self._last_annotated = annotated_bgr
                self.last_helmet_cnt = helmet_cnt or 0 if compliance is not None else None
                self.last_no_helmet_cnt = no_helmet_cnt or 0 if compliance is not None else None
                self.last_compliance = float(compliance) if compliance is not None else None

    def recv(self, frame):
        img_bgr = frame.to_ndarray(format="bgr24")

        # Downscale to target width for speed (keep aspect)
        if self.target_width and img_bgr.shape[1] != self.target_width:
            h, w = img_bgr.shape[:2]
            new_h = max(1, int(h * (self.target_width / w)))
            img_bgr = cv2.resize(img_bgr, (self.target_width, new_h), interpolation=cv2.INTER_LINEAR)

        # Enqueue latest frame (overwrite), return last annotated result immediately
        with self._lock:
            self._pending_frame = img_bgr.copy()
            output = self._last_annotated.copy() if self._last_annotated is not None else img_bgr

        return output

    def __del__(self):
        self._running = False


def run_webcam_webrtc(cfg):
    st.subheader("Webcam (Browser via WebRTC)")
    st.info("Click Start and allow camera access. For performance: reduce Target width and FPS, choose a smaller Image size.")

    target_width = st.select_slider("Target width (downscale)", options=[320, 480, 640, 800, 960, 1280], value=480)
    webcam_fps = st.select_slider("Requested camera FPS", options=[10, 15, 20, 24, 30], value=20)
    show_fps = st.checkbox("Overlay inference FPS", value=True)

    # PPE single-line placeholder
    ppe_line = st.empty()

    rtc_configuration = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

    def factory():
        return YOLOv8AsyncTransformer(
            model_path=cfg["model_path"],
            device=cfg["device"],
            conf=cfg["conf"],
            iou=cfg["iou"],
            imgsz=cfg["imgsz"],
            max_det=cfg["max_det"],
            agnostic_nms=cfg["agnostic_nms"],
            show_labels=cfg["show_labels"],
            line_width=cfg["line_width"],
            target_width=target_width,
            show_fps=show_fps,
            alert_cfg=cfg["alert_cfg"] if cfg["enable_alerts"] else None,
        )

    ctx = webrtc_streamer(
        key="helmet-yolo-stream",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_configuration,
        media_stream_constraints={
            "video": {
                "frameRate": {"ideal": webcam_fps, "max": webcam_fps},
                "width": {"ideal": target_width},
            },
            "audio": False,
        },
        video_transformer_factory=factory,
    )

    # Live PPE single-line refresher loop
    refresh_interval_ms = 300
    if ctx and ctx.state.playing:
        try:
            while ctx.state.playing:
                vt = ctx.video_transformer
                if vt is not None and vt.last_compliance is not None:
                    ppe_line.markdown(
                        ppe_status_line(vt.last_helmet_cnt or 0, vt.last_no_helmet_cnt or 0, vt.last_compliance),
                        unsafe_allow_html=True,
                    )
                time.sleep(refresh_interval_ms / 1000.0)
        except Exception:
            pass


# ---------------------------
# Main
# ---------------------------

def main():
    st.title("Helmet Detection - YOLO + Streamlit")
    st.caption("Video, Webcam, and URL/RTSP with cached YOLO, CUDA half precision, per-class legend, Person tracking IDs, PPE metrics (single line), email alerts, and optional exports. Unwanted classes (vehicle, Safety Cone, machinery) are removed.")

    cfg = sidebar_controls()

    if cfg["model_path"] and not os.path.exists(cfg["model_path"]):
        st.warning("Model file not found at the provided path. Set the correct path in the sidebar or place best.pt next to app.py.")

    if cfg["source"] == "Video file":
        run_video_file(cfg)
    elif cfg["source"] == "URL/RTSP":
        run_url_rtsp(cfg)
    else:
        run_webcam_webrtc(cfg)

    st.markdown("---")
    st.markdown(
        "- Email alerts: triggered when 'No Helmet' persists for N consecutive frames; cooldown prevents spam and an annotated snapshot can be attached.\n"
        "- Configure SMTP in the sidebar (prefer Streamlit Secrets in production). Gmail typically needs an app password.\n"
        "- For speed, reduce Image size, enable frame skipping (file/RTSP), or downscale webcam target width and FPS.\n"
        "- GPU requires a proper PyTorch CUDA install; the app uses half-precision automatically on CUDA."
    )


if __name__ == "__main__":
    main()