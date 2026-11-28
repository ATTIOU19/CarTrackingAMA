"""Streamlit demo for oriented vehicle detection and EKF-based tracking."""

import math
import tempfile
from pathlib import Path

import cv2
import streamlit as st
from ultralytics import YOLO

from core.obb_ekf import OBBEKFTracker

st.set_page_config(page_title="YOLO OBB + EKF", page_icon="🎯", layout="wide")
st.title("🎯 YOLO OBB detection + EKF tracking")
st.caption(
    "This page requires OBB-trained weights. The repository's regular best.pt "
    "is not compatible; train weights with scripts/train_obb.py first."
)

weights = st.file_uploader("Upload OBB checkpoint (.pt)", type=["pt"])
video = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov", "mkv", "m4v"])
if weights is None or video is None:
    st.info("Upload an OBB-trained .pt checkpoint and a video to start.")
    st.stop()

conf = st.sidebar.slider("Detection confidence", 0.05, 0.95, 0.30, 0.05)
imgsz = st.sidebar.select_slider("Inference size", [480, 640, 960, 1280], value=640)
max_age = st.sidebar.slider("Track retention (frames)", 1, 120, 30)
max_distance = st.sidebar.slider("Association distance (pixels)", 20, 300, 100, 10)
limit_seconds = st.sidebar.number_input("Limit processing (seconds; 0 = full video)", 0, 3600, 30, 5)

@st.cache_resource(show_spinner="Loading OBB model…")
def load_model(path: str) -> YOLO:
    model = YOLO(path)
    if getattr(model, "task", None) != "obb":
        raise ValueError(
            f"Expected an OBB checkpoint, but this model task is {getattr(model, 'task', 'unknown')!r}. "
            "Train/export an OBB model before using this page."
        )
    return model


if st.button("Run OBB detection and tracking", type="primary"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as model_file:
        model_file.write(weights.getbuffer())
        model_path = model_file.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix) as video_file:
        video_file.write(video.getbuffer())
        video_path = video_file.name

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        st.error("Could not read the uploaded video.")
        st.stop()

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and 1 <= fps <= 240 else 25.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    limit = int(limit_seconds * fps) if limit_seconds else 0
    total = min(frame_count, limit) if frame_count and limit else (frame_count or limit)

    try:
        model = load_model(model_path)
    except Exception as error:
        capture.release()
        st.error(str(error))
        st.stop()

    tracker = OBBEKFTracker(max_age=max_age, max_center_distance=max_distance)
    display = st.empty()
    progress = st.progress(0.0) if total else st.empty()
    frame_index = 0
    names = model.names

    while capture.isOpened() and (not total or frame_index < total):
        ok, frame = capture.read()
        if not ok:
            break
        result = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        detections = []
        obb = result.obb
        if obb is not None and len(obb) > 0:
            polygons = obb.xyxyxyxy.cpu().numpy()
            xywhr = obb.xywhr.cpu().numpy()
            classes = obb.cls.int().cpu().numpy()
            confidences = obb.conf.cpu().numpy()
            for polygon, box, class_id, confidence in zip(polygons, xywhr, classes, confidences):
                cx, cy, width, height, angle = box
                detections.append({
                    "polygon": polygon.astype("float32"),
                    "center": (float(cx), float(cy)),
                    "size": (float(width), float(height)),
                    "angle": float(angle),
                    "class_id": int(class_id),
                    "confidence": float(confidence),
                })

        tracks = tracker.update(detections)
        for track in tracks:
            polygon = track["polygon"].astype("int32").reshape((-1, 1, 2))
            color = (60, 210, 80)
            cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)
            class_name = names.get(track["class_id"], str(track["class_id"]))
            label = f"#{track['track_id']} {class_name} {track['confidence']:.2f}"
            anchor = tuple(int(value) for value in polygon[0, 0])
            cv2.putText(frame, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        display.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
        frame_index += 1
        if total:
            progress.progress(min(frame_index / total, 1.0))

    capture.release()
    Path(video_path).unlink(missing_ok=True)
    Path(model_path).unlink(missing_ok=True)
    st.success(f"Finished: processed {frame_index} frame(s) at {fps:.1f} source FPS.")
