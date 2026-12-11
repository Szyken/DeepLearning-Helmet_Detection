import hashlib
import json
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageOps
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
mode = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True)
image_file = (
    st.file_uploader("Pilih gambar JPG atau PNG", type=["jpg", "jpeg", "png"])
    if mode == "Unggah foto"
    else st.camera_input("Ambil foto")
)
if image_file is not None:
    try:
        with Image.open(image_file) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        st.error("Gambar tidak bisa dibuka. Coba foto JPG atau PNG lain.")
        st.stop()

    with st.spinner("Mendeteksi helm..."), prediction_lock:
        result = model.predict(
            image, conf=confidence, imgsz=size, verbose=False, **options
        )[0]
        annotated = result.plot()

    st.image(annotated, channels="BGR", caption="Hasil deteksi")
    if not len(result.boxes):
        st.info("Belum ada deteksi pada confidence ini.")
