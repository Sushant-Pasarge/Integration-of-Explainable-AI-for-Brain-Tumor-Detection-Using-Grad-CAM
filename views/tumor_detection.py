"""Tumor Detection — the original prediction workflow, unchanged."""

from __future__ import annotations

import streamlit as st

from components.inputs import render_image_source
from components.ui import (
    confidence_color,
    confidence_label,
    disclaimer_banner,
    page_header,
    probability_bars,
    require_model,
    section,
    step_title,
)
from src.config import CLASS_DESCRIPTIONS
from src.inference import analyze, available_prediction_models, build_pdf
from src.utils import LABELS, is_likely_mri

page_header(
    "🔬",
    "Tumor Detection",
    "Upload a brain MRI scan — or start from a bundled sample — and the trained "
    "checkpoint returns a tumor class, full per-class probabilities, a Grad-CAM "
    "explanation and a downloadable PDF report.",
)
disclaimer_banner()

if not require_model():
    st.stop()


def render_results(mri_bytes: bytes, model_name: str) -> None:
    # `gradcam` is the Grad-CAM overlay, exactly what the original app showed.
    image, top_idx, probs, gradcam, _ = analyze(mri_bytes, model_name)

    label = LABELS[top_idx]
    confidence = float(probs[top_idx])
    conf_pct = confidence * 100

    step_title(2, "Result")

    is_mri, _diagnostics = is_likely_mri(image)
    if not is_mri:
        st.markdown(
            '<div class="ood-banner">⚠️ <strong>This image does not look like a brain MRI.</strong> '
            "The model was trained on grayscale MRI scans only and will still output "
            "a confident-looking prediction for any image you give it. "
            "Treat the result below as <em>not meaningful</em>.</div>",
            unsafe_allow_html=True,
        )

    col_pred, col_imgs = st.columns([1, 1.2], gap="large")

    with col_pred:
        st.markdown(
            f"""
            <div class="pred-card">
              <span class="label-tag">Prediction</span>
              <h2>{label}</h2>
              <div class="conf">{confidence_label(confidence)}</div>
              <div class="conf-val" style="color:{confidence_color(confidence)};">{conf_pct:.1f}%</div>
              <div class="desc">{CLASS_DESCRIPTIONS[label]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Per-class probability**")
        probability_bars(probs, top_idx)

    with col_imgs:
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(
                image,
                caption=f"Uploaded · {st.session_state.get('mri_source', '')}",
                width="stretch",
            )
        with img_col2:
            st.image(gradcam, caption="Grad-CAM · model focus", width="stretch")

    render_step_3(mri_bytes, label, probs, model_name)


def render_step_3(mri_bytes: bytes, label: str, probs, model_name: str) -> None:
    step_title(3, "Download report")
    pdf_bytes = build_pdf(
        mri_bytes,
        label,
        tuple(float(p) for p in probs),
        model_name=model_name,
    )
    cdl, cdr = st.columns([1, 3])
    with cdl:
        st.download_button(
            "📄 Download PDF report",
            data=pdf_bytes,
            file_name=f"mri_report_{label.replace(' ', '_').lower()}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with cdr:
        st.caption(
            "The PDF includes the uploaded image, Grad-CAM heatmap, prediction, "
            "per-class probabilities, timestamp, and the disclaimer."
        )


model_labels = {
    "custom_cnn": "Custom CNN",
    "vgg16": "VGG16",
    "alexnet": "AlexNet",
}
available_models = available_prediction_models()
selected_model = "custom_cnn"
if len(available_models) > 1:
    selected_model = st.selectbox(
        "Prediction model",
        available_models,
        format_func=model_labels.__getitem__,
        key="prediction_model",
    )

image = render_image_source()

if image is None:
    st.info("👆 Upload an MRI or click a sample to begin.")
    section(
        "🧭",
        "What this page returns",
        "Every prediction is produced by the same checkpoint (`models/model_38`) "
        "that ships with this repository: one forward pass, softmax over the four "
        "tumor classes, a Grad-CAM pass on the last BatchNorm layer, and an "
        "optional PDF export of the result.",
    )
    st.markdown(
        "- **Prediction** — the highest-probability class with a confidence band\n"
        "- **Per-class probabilities** — the full softmax distribution, not just the top label\n"
        "- **Grad-CAM** — where in the scan the network's evidence came from\n"
        "- **PDF report** — image, heatmap, probabilities and disclaimer in one file"
    )
    st.page_link("views/explainable_ai.py", label="Inspect the explanation in detail", icon="🧠")
else:
    render_results(st.session_state["mri_bytes"], selected_model)
    st.markdown("---")
    st.page_link(
        "views/explainable_ai.py",
        label="See the original, heatmap and overlay side by side",
        icon="🧠",
    )
