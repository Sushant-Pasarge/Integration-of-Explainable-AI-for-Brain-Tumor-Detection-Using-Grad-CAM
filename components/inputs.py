"""MRI image input: file upload plus one-click sample scans."""

from __future__ import annotations

from io import BytesIO

import streamlit as st
from PIL import Image

from components.ui import step_title
from src.inference import list_sample_images


def render_image_source(*, key_prefix: str = "", step: int = 1) -> Image.Image | None:
    """Upload/sample picker backed by ``st.session_state['mri_bytes']``."""
    step_title(step, "Choose an MRI image")

    col_upload, col_samples = st.columns([1, 1.4], gap="large")

    with col_upload:
        st.markdown("**Upload your scan**")
        uploaded = st.file_uploader(
            "Upload a brain MRI",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            accept_multiple_files=False,
            key=f"{key_prefix}uploader",
        )
        if uploaded is not None:
            st.session_state["mri_bytes"] = uploaded.getvalue()
            st.session_state["mri_source"] = uploaded.name

    with col_samples:
        st.markdown("**Or try a sample**")
        samples = list_sample_images()
        sample_cols = st.columns(len(samples))
        for idx, (col, (name, data)) in enumerate(zip(sample_cols, samples), start=1):
            with col:
                st.image(data, width="stretch")
                if st.button(
                    f"▶ Sample {idx}",
                    key=f"{key_prefix}use_{name}",
                    width="stretch",
                    type="primary",
                ):
                    st.session_state["mri_bytes"] = data
                    st.session_state["mri_source"] = f"Sample {idx}"

    data = st.session_state.get("mri_bytes")
    if not data:
        return None
    return Image.open(BytesIO(data)).convert("RGB")
