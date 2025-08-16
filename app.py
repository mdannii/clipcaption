# app.py
import streamlit as st
import torch
from PIL import Image

# Import your functions
from generate_caption import (
    load_model_from_local,
    load_model_from_mlflow,
    infer
)

# Page config
st.set_page_config(page_title="AI Caption Generator", page_icon="🖼️", layout="wide")

# CSS for better look
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        padding: 8px 0;
        font-size: 16px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .caption-box {
        background-color: #f6f8fa;
        padding: 12px;
        border-radius: 8px;
        border-left: 6px solid #4CAF50;
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h2 style='text-align:center;color:#4CAF50;'>📸 AI Image Caption Generator</h2>", unsafe_allow_html=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Session variables
if "model" not in st.session_state:
    st.session_state.model = None
if "caption" not in st.session_state:
    st.session_state.caption = None
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None

# Layout: three columns
col1, col2, col3 = st.columns([1.2, 1.5, 1.3])

# --- Column 1: Model Loader ---
with col1:
    st.subheader("Load Model")
    model_source = st.radio("", ("Local", "MLflow"), horizontal=True, label_visibility="collapsed")

    if model_source == "Local":
        if st.button("Load Local Model"):
            with st.spinner("Loading local model..."):
                try:
                    st.session_state.model = load_model_from_local(device)
                    st.success("✅ Local model loaded!")
                except Exception as e:
                    st.error(f"Error: {e}")

    else:
        run_id = st.text_input("MLflow Run ID")
        if st.button("Load MLflow Model"):
            with st.spinner("Loading from MLflow..."):
                try:
                    if not run_id:
                        st.warning("Please enter a Run ID.")
                    else:
                        st.session_state.model = load_model_from_mlflow(run_id, device)
                        st.success("✅ MLflow model loaded!")
                except Exception as e:
                    st.error(f"Error: {e}")

# --- Column 2: Image Upload ---
with col2:
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader("Choose image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.session_state.uploaded_image = image
        st.image(image, caption="Uploaded Image", use_container_width=True)

# --- Column 3: Settings & Caption ---
with col3:
    st.subheader("Settings")
    max_length = st.slider("Max Length", 10, 50, 30)
    temperature = st.slider("Temperature", 0.1, 2.0, 0.7, 0.1)
    repetition_penalty = st.slider("Repetition Penalty", 1.0, 3.0, 1.2, 0.1)
    top_k = st.slider("Top-k", 0, 100, 50)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)

    if st.button("✨ Generate Caption"):
        if st.session_state.model is None:
            st.warning("⚠ Please load a model first.")
        elif st.session_state.uploaded_image is None:
            st.warning("⚠ Please upload an image.")
        else:
            with st.spinner("Generating caption..."):
                try:
                    st.session_state.caption = infer(
                        st.session_state.model,
                        st.session_state.uploaded_image,
                        device,
                        max_length=max_length,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        top_k=top_k,
                        top_p=top_p
                    )
                    st.success("✅ Caption Generated!")
                except Exception as e:
                    st.error(f"Error: {e}")

# --- Caption Output (fixed position) ---
if st.session_state.caption:
    st.markdown("---")
    st.markdown(f"<div class='caption-box'><strong>📝 Caption:</strong> {st.session_state.caption}</div>", unsafe_allow_html=True)
