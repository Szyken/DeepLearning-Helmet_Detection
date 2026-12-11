import hashlib
import json
from pathlib import Path
from threading import Lock

import av
import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO


@st.cache_resource
def load_model(path, modified_ns, expected_hash):
    with open(path, "rb") as checkpoint:
        actual_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if actual_hash != expected_hash:
        raise ValueError("best.pt dan config.json berasal dari paket yang berbeda.")
    return YOLO(path), Lock()


st.set_page_config(page_title="Deteksi Helm", page_icon="🏍️")
st.title("Deteksi Helm")
folder = Path(__file__).resolve().parent
try:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    weights = folder / "best.pt"
    if config["model"] != "YOLO26m" or config["weights"] != weights.name:
        raise ValueError("Gunakan pasangan best.pt dan config.json dari YOLO26m/deploy.")
    confidence = float(config["conf"])
    size = int(config["imgsz"])
    if not 0 < confidence < 1 or size <= 0:
        raise ValueError("Confidence atau ukuran input di config.json tidak valid.")
    options = {key: config[key] for key in ("rect", "augment", "max_det")}
    model, prediction_lock = load_model(
        str(weights), weights.stat().st_mtime_ns, config["sha256"]
    )
except (FileNotFoundError, KeyError, ValueError, TypeError) as error:
    st.error(f"Siapkan best.pt dan config.json di folder yang sama dengan app.py. {error}")
    st.stop()

st.caption(f"YOLO26m · {size} px · confidence {confidence:.2f}")


def detect(image):
    with prediction_lock:
        return model.predict(
            image, conf=confidence, imgsz=size, verbose=False, **options
        )[0]


mode = st.radio("Sumber gambar", ["Webcam live", "Unggah foto"], horizontal=True)
if mode == "Webcam live":
    st.write("Klik **Start** dan izinkan akses kamera.")
    ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        turn = st.secrets.get("webrtc_turn")
    except FileNotFoundError:
        turn = None
    if turn:
        required = ("urls", "username", "credential")
        if not all(turn.get(key) for key in required):
            st.error("Pengaturan TURN perlu urls, username, dan credential.")
            st.stop()
        ice_servers.append({key: turn[key] for key in required})

    def annotate_frame(frame):
        result = detect(frame.to_ndarray(format="bgr24"))
        output = av.VideoFrame.from_ndarray(result.plot(), format="bgr24")
        if frame.time_base is not None:
            output.pts, output.time_base = frame.pts, frame.time_base
        return output

    webrtc_streamer(
        key="helmet-live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": ice_servers},
        media_stream_constraints={
            "audio": False,
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                      "frameRate": {"ideal": 10, "max": 15}},
        },
        video_frame_callback=annotate_frame,
        async_processing=True,
    )
else:
    image_file = st.file_uploader("Pilih gambar JPG atau PNG", type=["jpg", "jpeg", "png"])
    if image_file is None:
        st.stop()
    try:
        with Image.open(image_file) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        st.error("Gambar tidak bisa dibuka. Coba foto JPG atau PNG lain.")
        st.stop()

    with st.spinner("Mendeteksi helm..."):
        result = detect(image)
    st.image(result.plot(), channels="BGR", caption="Hasil deteksi")
    if not len(result.boxes):
        st.info("Belum ada deteksi pada confidence ini.")
