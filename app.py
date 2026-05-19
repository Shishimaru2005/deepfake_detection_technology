from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import streamlit as st
import torch
from PIL import Image

from model import load_checkpoint, predict_proba, classify_probabilities
from utils import image_transform, read_video_frames, frame_to_tensor


st.set_page_config(
    page_title="DeepFake Detection Pro",
    page_icon="🕵️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .title-box {
        padding: 1.2rem 1.4rem;
        border-radius: 22px;
        background: linear-gradient(135deg, #0f172a 0%, #111827 100%);
        color: white;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .metric-card {
        padding: 1rem 1.1rem;
        border-radius: 18px;
        border: 1px solid rgba(148,163,184,0.25);
        background: rgba(15,23,42,0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="title-box">
        <h1 style="margin:0;">DeepFake Detection Pro</h1>
        <p style="margin:0.35rem 0 0 0; opacity:0.85;">Image and video deepfake detection with a pretrained EfficientNet-B0 baseline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1.1, 0.9], gap="large")

with st.sidebar:
    st.header("Model Settings")
    checkpoint_path = st.text_input("Checkpoint path", value="checkpoints/deepfake_efficientnet_b0.pth")
    threshold = st.slider("Fake threshold", 0.05, 0.95, 0.50, 0.01)
    max_frames = st.slider("Video frames to sample", 4, 48, 16, 1)
    st.caption("The model returns a probability for FAKE and REAL.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def get_model(path: str):
    p = Path(path)
    if not p.exists():
        return None
    return load_checkpoint(p, device)

model = get_model(checkpoint_path)

with col1:
    uploaded = st.file_uploader("Upload an image or video", type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "mov", "avi", "mkv"])

with col2:
    st.markdown("### Project workflow")
    st.write("1. Upload a face image or video.")
    st.write("2. The app preprocesses the media and sends it through the pretrained classifier.")
    st.write("3. For videos, sampled frame scores are averaged into one final decision.")

if uploaded is not None and model is not None:
    suffix = Path(uploaded.name).suffix.lower()

    if suffix in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        image = Image.open(uploaded).convert("RGB")
        tensor = image_transform(image)
        real_prob, fake_prob = predict_proba(model, tensor, device)
        result = classify_probabilities(real_prob, fake_prob, threshold)

        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", result.label)
        c2.metric("Fake probability", f"{result.fake_probability:.2%}")
        c3.metric("Real probability", f"{result.real_probability:.2%}")

        st.image(image, caption="Uploaded image", use_column_width=True)

    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            video_path = tmp.name

        frames = read_video_frames(video_path, max_frames=max_frames, step=10)
        if not frames:
            st.error("Could not read frames from the uploaded video.")
        else:
            frame_scores = []
            preview_cols = st.columns(min(4, len(frames)))

            for i, frame in enumerate(frames):
                tensor = frame_to_tensor(frame)
                real_prob, fake_prob = predict_proba(model, tensor, device)
                frame_scores.append((real_prob, fake_prob))

                if i < len(preview_cols):
                    preview_cols[i].image(frame, caption=f"Frame {i+1}", use_column_width=True)

            real_avg = float(np.mean([x[0] for x in frame_scores]))
            fake_avg = float(np.mean([x[1] for x in frame_scores]))
            result = classify_probabilities(real_avg, fake_avg, threshold)

            c1, c2, c3 = st.columns(3)
            c1.metric("Decision", result.label)
            c2.metric("Average fake probability", f"{result.fake_probability:.2%}")
            c3.metric("Average real probability", f"{result.real_probability:.2%}")

            st.subheader("Frame-level scores")
            st.dataframe(
                {
                    "frame": list(range(1, len(frame_scores) + 1)),
                    "real_probability": [round(x[0], 4) for x in frame_scores],
                    "fake_probability": [round(x[1], 4) for x in frame_scores],
                },
                use_container_width=True,
            )

elif uploaded is not None and model is None:
    st.warning("Checkpoint not found. Train the model first or set the correct checkpoint path.")

st.divider()
st.caption("Baseline project for educational and portfolio use. For stronger results, add face detection/cropping and train on a larger dataset.")
