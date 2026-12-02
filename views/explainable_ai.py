"""Explainable AI — Grad-CAM, Score-CAM and SHAP views for the trained CNN."""

from __future__ import annotations

import streamlit as st

from components.inputs import render_image_source
from components.ui import (
    chips,
    disclaimer_banner,
    page_header,
    probability_bars,
    require_model,
    section,
)
from src.config import DEVICE
from src.inference import analyze, get_model, preprocess
from src.model import get_gradcam_target_layer
from src.utils import LABELS, compute_scorecam_maps, compute_shap_values

page_header(
    "🧠",
    "Explainable AI",
    "Understand why the network predicted a class: the original scan, the "
    "Grad-CAM heatmap on its own, and the heatmap overlaid on the MRI.",
)
disclaimer_banner()

section(
    "🔎",
    "How the explanation is produced",
    "Grad-CAM back-propagates the score of the predicted class to the last "
    "convolutional feature block and weights each activation map by its "
    "gradient, producing a coarse localisation of the evidence the network "
    "used. Score-CAM re-uses the same target block but weights the maps by "
    "the classifier's confidence on the masked input, so no gradient is "
    "needed to build the map. SHAP values are additive feature-attribution "
    "scores computed on a compact background sample, so they are exact for "
    "the local model the explainer is fitted on and fast enough on CPU.",
)
chips(
    [
        "Method: Grad-CAM",
        "Method: Score-CAM",
        "Method: SHAP",
        "Target layer: bn4 (last BatchNorm)",
        "Target class: predicted class",
        "Input: 224×224 RGB, ImageNet normalisation",
        f"Device: {DEVICE.upper()}",
    ]
)

if not require_model():
    st.stop()

image = render_image_source(step=1)

if image is None:
    st.info("👆 Upload an MRI or click a sample above to compute its explanation.")
    st.stop()
else:
    mri_bytes = st.session_state["mri_bytes"]
    image, top_idx, probs, mid_overlay, mid_heatmap = analyze(mri_bytes)
    model = get_model()
    image_tensor = preprocess(image).to(DEVICE)
    target_layer = get_gradcam_target_layer(model)

    section("🖼️", "Original · heatmap · overlay")
    st.caption(
        f"Explanation for the predicted class **{LABELS[top_idx]}** "
        f"({float(probs[top_idx]) * 100:.1f}% confidence). "
        "Warm colours mark regions that increased the class score; cool or "
        "blank regions contributed little."
    )

    col_original, col_heatmap, col_overlay = st.columns(3, gap="medium")
    with col_original:
        st.image(
            image,
            caption=f"Original MRI · {st.session_state.get('mri_source', 'input')}",
            width="stretch",
        )
    with col_heatmap:
        st.image(
            mid_heatmap,
            caption="Grad-CAM heatmap (grayscale base)",
            width="stretch",
        )
    with col_overlay:
        st.image(
            mid_overlay,
            caption="Grad-CAM overlay on the scan",
            width="stretch",
        )

    col_probs, col_notes = st.columns([1, 1.1], gap="large")
    with col_probs:
        st.markdown("**Per-class probability**")
        probability_bars(probs, top_idx)
    with col_notes:
        st.markdown("**How to read it**")
        st.markdown(
            "- The map is **low-resolution by construction** — it is a weighted "
            "sum of the last convolutional feature maps, then upsampled to "
            "the scan.\n"
            "- It shows **where evidence was concentrated**, not a segmented "
            "tumour boundary, and it is not a clinical finding.\n"
            "- A diffuse or edge-focused map is a signal that the prediction "
            "may rely on artefacts rather than anatomy."
        )

section("🧭", "Interpretation caveats")
st.markdown(
    "- Grad-CAM and Score-CAM are **post-hoc saliency approximations**, not "
    "causal explanations.\n"
    "- Maps are computed for the predicted class only; there is no per-class "
    "comparison view yet.\n"
    "- The visualisation inherits every bias of the trained checkpoint, "
    "including sensitivity to scanner, contrast and framing differences."
)

section("🧪", "Additional explanation methods")
st.caption(
    "The methods below are implemented with the trained checkpoint and the "
    "image you uploaded. Scores are shown only when the explainer finished "
    "successfully; if a method fails, the error is reported without any "
    "fabricated number."
)

# --- Score-CAM -------------------------------------------------------------
with st.expander("Score-CAM  ·  confidence-weighted attention maps"):
    st.caption(
        "Each feature map of the last convolutional block is weighted by the "
        "classifier's confidence on the map-masked input. No gradient is "
        "needed to build the map, so the heat map is a weighted sum of "
        "forward-pass activations rather than a gradient map."
    )
    try:
        with st.status("Computing Score-CAM…", expanded=True) as status:
            scorecam_overlay, scorecam_heatmap = compute_scorecam_maps(
                model=model,
                image_tensor=image_tensor,
                target_layer=target_layer,
                predicted_class=int(top_idx),
                original_pil=image,
            )
            status.update(label="Score-CAM computed.", state="complete", expanded=False)
    except Exception as exc:
        status.update(label="Score-CAM failed.", state="running", expanded=False)
        st.error(f"Score-CAM could not be computed for this scan: {exc}")
        scorecam_overlay = None
        scorecam_heatmap = None

    if scorecam_overlay is not None:
        sc = scorecam_overlay
        col_sc_a, col_sc_b = st.columns(2, gap="medium")
        with col_sc_a:
            st.image(
                sc,
                caption="Score-CAM overlay on the scan",
                width="stretch",
            )
        with col_sc_b:
            st.image(
                scorecam_heatmap,
                caption="Score-CAM heatmap (grayscale base)",
                width="stretch",
            )

# --- SHAP ------------------------------------------------------------------
with st.expander("SHAP  ·  additive feature attributions"):
    st.caption(
        "SHAP values assign each pixel an attributable share of the "
        "predicted class's probability, and the summary plot shows those "
        "attributions as a colour-coded heatmap on the scan. The explainer "
        "is fitted on a compact background sample (a subset of the same "
        "image) so it runs in seconds on CPU, and no value is shown if the "
        "explainers do not finish."
    )
    try:
        with st.status("Computing SHAP…", expanded=True) as status:
            shap_values, shap_summary_plot = compute_shap_values(
                model=model,
                image_tensor=image_tensor,
                original_pil=image,
                predicted_class=int(top_idx),
                top_idx=int(top_idx),
                probs=probs,
            )
            status.update(label="SHAP computed.", state="complete", expanded=False)
    except Exception as exc:
        status.update(label="SHAP failed.", state="running", expanded=False)
        st.error(f"SHAP could not be computed for this scan: {exc}")
        shap_summary_plot = None

    if shap_summary_plot is not None:
        sh = shap_summary_plot
        col_sh_a, col_sh_b = st.columns(2, gap="medium")
        with col_sh_a:
            st.image(
                sh,
                caption="SHAP attribution plot",
                width="stretch",
            )
        with col_sh_b:
            st.caption(
                f"Top predicted class: **{LABELS[top_idx]}** "
                f"({float(probs[top_idx]) * 100:.1f}%)."
            )
            st.caption(
                "Red pixels pushed the prediction toward the predicted class; "
                "blue pixels pushed it away. Color intensity is proportional "
                "to the magnitude of the attributable change."
            )
    else:
        sh = None

# --- Method comparison -----------------------------------------------------
with st.expander("Explanation comparison", expanded=False):
    col_c, col_h, col_s, col_note = st.columns([1.2, 1, 1, 1.4])
    with col_c:
        st.markdown("**Grad-CAM**")
        st.image(mid_heatmap, caption="heatmap", width="stretch")
        st.image(mid_overlay, caption="overlay", width="stretch")
    with col_h:
        st.markdown("**Score-CAM**")
        if scorecam_heatmap is not None:
            st.image(
                scorecam_heatmap,
                caption="heatmap",
                width="stretch",
            )
            st.image(
                scorecam_overlay,
                caption="overlay",
                width="stretch",
            )
        else:
            st.info("Score-CAM not computed.")
    with col_s:
        st.markdown("**SHAP**")
        if sh is not None:
            st.image(
                sh,
                caption="summary plot",
                width="stretch",
            )
        else:
            st.info("SHAP not computed.")
    with col_note:
        st.markdown("**Reading the four maps**")
        st.markdown(
            "- All three maps are visualisations of the same prediction, so "
            "the regions they highlight should agree in broad outline.\n"
            "- Grad-CAM and Score-CAM are continuous (floating point) maps "
            "that need a colour scale; SHAP attributions are signed values, "
            "so the SHAP plot is rendered with a diverging colour scale where "
            "red is evidence for the predicted class and blue is evidence "
            "against it.\n"
            "- If a method could not be computed for this scan, its panel is "
            "empty and the error was reported above — no placeholder is "
            "shown."
        )
