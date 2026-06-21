import streamlit as st
import numpy as np
from PIL import Image
import cv2
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pipeline.inference_pipeline import run_pipeline

# -------------------------------
# PAGE SETTINGS
# -------------------------------
st.set_page_config(page_title="Brain Tumor Detection", layout="centered")

st.title("🧠 Brain Tumor Detection System")

st.write("Upload an MRI image to analyze")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    # Load image
    image = Image.open(uploaded_file).convert("L")
    image_np = np.array(image)

    st.image(image_np, caption="📥 Input MRI", use_column_width=True)

    st.write("⏳ Processing...")

    # -------------------------------
    # RUN PIPELINE
    # -------------------------------
    result = run_pipeline(image_np)

    # -------------------------------
    # HANDLE NO TUMOR CASE
    # -------------------------------
    if result["tumor_detected"] == False:
        st.error("❌ No tumor detected")
        st.stop()

    # -------------------------------
    # DISPLAY RESULTS
    # -------------------------------
    st.success("✅ Tumor Detected")

    st.subheader("📊 Diagnosis")

    st.write(f"**Tumor Type:** {result['tumor_type']}")
    st.write(f"**Confidence:** {result['confidence']:.4f}")
    st.write(f"**Area:** {result['area']}")
    st.write(f"**Centroid (Location):** {result['centroid']}")
    st.write(f"**Approx Volume:** {result['volume']}")

    # -------------------------------
    # IMAGES
    # -------------------------------
    st.subheader("🧠 Visual Results")

    st.image(result["mask_overlay"], caption="Tumor Segmentation", use_column_width=True)

    st.image(result["bbox_image"], caption="Tumor Localization (Bounding Box)", use_column_width=True)

    st.image(result["gradcam"], caption="Grad-CAM Explanation", use_column_width=True)