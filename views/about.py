"""About Project — problem, methodology, stack, limitations, future scope."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui import (
    cards,
    chips,
    disclaimer_banner,
    page_header,
    section,
    stats,
)
from src.config import DATASET_URL, INPUT_SIZE, MODEL_VERSION
from src.metrics import (
    EVAL_IMAGES,
    TEST_ACCURACY_PCT,
    TRAINING_RUN,
    TRANSFER_MODEL_INFO,
    load_transfer_evaluation,
    transfer_model_status,
)

baseline_status_lines = []
for baseline_name, baseline_info in TRANSFER_MODEL_INFO.items():
    baseline_result = load_transfer_evaluation(baseline_name)
    if baseline_result is not None:
        baseline_status_lines.append(
            f"{baseline_info['label']}: evaluated at "
            f"{baseline_result['accuracy'] * 100:.2f}% accuracy on "
            f"{baseline_result['eval_images']} scans"
        )
    else:
        baseline_status = transfer_model_status(baseline_name)
        baseline_status_lines.append(
            f"{baseline_info['label']}: "
            f"{baseline_status.get('message', baseline_status['status'])}"
        )

page_header(
    "ℹ️",
    "About Project",
    "The research case behind this dashboard: what problem it addresses, how it is "
    "built, what it can and cannot claim, and where it could go next.",
)
disclaimer_banner()

stats(
    [
        {"label": "Task", "value": "4-class", "sub": "MRI tumour classification"},
        {"label": "Checkpoint", "value": MODEL_VERSION, "sub": "Shipped with the repo, unchanged"},
        {"label": "Test accuracy", "value": f"{TEST_ACCURACY_PCT}%", "sub": f"Measured on {EVAL_IMAGES} scans"},
        {"label": "Explainability", "value": "Grad-CAM", "sub": "Score-CAM / SHAP: Pending"},
    ]
)

section("❗", "Problem statement")
st.markdown(
    "Radiologists interpret brain MRI scans under time pressure, and the visual "
    "difference between a healthy scan and one containing a pituitary tumour, glioma "
    "or meningioma can be subtle. Automated classification can support triage and "
    "research, but a black-box score is of limited value in a clinical-adjacent "
    "setting: a reviewer needs to know *which part of the image* drove the answer.\n\n"
    "This project addresses both halves of that problem for a small, reproducible "
    "setup: a compact CNN that classifies four scan categories, paired with Grad-CAM "
    "explanations and full probability output, packaged in a dashboard that reports "
    "its own measured performance without embellishment."
)

section("🎯", "Project objectives")
cards(
    [
        {
            "icon": "🧠",
            "title": "Classify four categories",
            "body": "No Tumor, Pituitary, Glioma and Meningioma, from a single 224×224 "
            "MRI slice, using a model that trains and serves on CPU.",
        },
        {
            "icon": "🔥",
            "title": "Explain every prediction",
            "body": "Produce a Grad-CAM map from the same forward pass, plus the full "
            "softmax distribution, so outputs can be inspected rather than trusted.",
        },
        {
            "icon": "📄",
            "title": "Make results portable",
            "body": "Export the scan, heatmap, prediction, probabilities and disclaimer "
            "as a self-contained PDF report.",
        },
        {
            "icon": "📏",
            "title": "Report honestly",
            "body":             "Show measured metrics with provenance, and report real training status "
            "instead of filling missing results with estimates.",
        },
    ],
    columns=2,
)

section("🔬", "Methodology")
st.markdown(
    "**1. Data preparation.** The Kaggle brain-tumour MRI dataset is loaded with a "
    "custom `Dataset` class; labels come from folder names. Training images are "
    "augmented with random horizontal/vertical flips and ±10° rotation, then resized "
    "to 224×224 and ImageNet-normalised.\n\n"
    "**2. Model.** A four-block convolutional network (Conv → BatchNorm → ReLU → "
    "MaxPool) followed by FC(4608→512) → Dropout(0.5) → FC(512→classes), trained from "
    f"scratch with {TRAINING_RUN['optimizer']} at learning rate "
    f"{TRAINING_RUN['learning_rate']} and cross-entropy loss for "
    f"{TRAINING_RUN['epochs']} epochs, batch size {TRAINING_RUN['batch_size']}.\n\n"
    "**3. Transfer baselines.** VGG16 and AlexNet normally use frozen ImageNet "
    "feature extractors with newly trained four-class heads. If VGG16 weights "
    "cannot be downloaded, its full network is trained from scratch instead and "
    "the dashboard labels it accordingly. Their Training folders are "
    "stratified into the same reproducible 80/20 train/validation split; validation "
    "loss selects the saved checkpoint.\n\n"
    "**4. Evaluation.** Baselines use the untouched `Dataset/Testing` folders only "
    "after training. Their results are published only after evaluation finishes. "
    f"The Custom CNN's recorded result remains the notebook's {EVAL_IMAGES}-image "
    "split.\n\n"
    "**5. Explainability.** Grad-CAM hooks the last BatchNorm layer (`bn4`), uses the "
    "gradient of the predicted class score to weight the final feature maps, and "
    "upsamples the result onto the scan.\n\n"
    "**6. Serving.** Streamlit multipage dashboard: one shared cached inference "
    "pipeline, reusable UI components, reportlab for the PDF export."
)

section("🧰", "Technology stack")
stack_df = pd.DataFrame(
    [
        {"Layer": "Deep learning", "Tool": "PyTorch 2.5, torchvision 0.20", "Role": "Model definition, training, inference"},
        {"Layer": "Explainability", "Tool": "pytorch-grad-cam 1.5", "Role": "Grad-CAM heatmaps and overlays"},
        {"Layer": "Interface", "Tool": "Streamlit 1.56", "Role": "Multipage dashboard, file upload, charts"},
        {"Layer": "Reporting", "Tool": "ReportLab 4.4", "Role": "PDF report generation"},
        {"Layer": "Imaging", "Tool": "Pillow, NumPy, OpenCV (headless)", "Role": "Image loading, resizing, compositing"},
        {"Layer": "Data tooling", "Tool": "pandas, scikit-learn", "Role": "Tables and evaluation metrics"},
        {"Layer": "Packaging", "Tool": "uv, pyproject.toml, Docker", "Role": "Locked dependencies and container deploy"},
        {"Layer": "Runtime", "Tool": f"Python 3.12, CPU/GPU auto-detect ({INPUT_SIZE[0]}×{INPUT_SIZE[1]} input)", "Role": "Local (Windows/Linux) and container hosting"},
    ]
)
st.dataframe(stack_df, hide_index=True, width="stretch")
chips(["PyTorch", "Streamlit", "Grad-CAM", "ReportLab", "NumPy", "Pillow", "OpenCV", "uv", "Docker"])

section("⚠️", "Limitations")
st.markdown(
    "These are properties of the current research setup, stated plainly:\n\n"
    "- **Single dataset.** All results come from one Kaggle collection; there is no "
    "external or cross-site validation.\n"
    "- **Different recorded evaluation partitions.** The Custom CNN result is from "
    f"the notebook's {EVAL_IMAGES}-scan split; VGG16 and AlexNet use all images in "
    "`Dataset/Testing`.\n"
    "- **Possible leakage.** Splitting is image-level, not patient-level; near-duplicate "
    "slices of the same subject could appear in both halves.\n"
    "- **No Custom CNN ROC-AUC.** The original notebook did not export per-class "
    "probabilities. The new baseline evaluation saves ROC-AUC when each class is "
    "present in the test set.\n"
    "- **One explanation method.** Only Grad-CAM is implemented. Score-CAM and SHAP are "
    "explicitly Pending — no claims are made about them.\n"
    f"- **Transfer baseline status.** {'; '.join(baseline_status_lines)}.\n"
    "- **No distribution robustness.** Non-MRI inputs still produce a confident "
    "prediction; the app only warns via a heuristic grayscale/darkness check.\n"
    "- **Not a medical device.** No regulatory review, no clinical validation, no "
    "calibration study."
)

section("🔭", "Future scope")
cards(
    [
        {
            "icon": "🧪",
            "title": "Additional saliency methods",
            "body": "Implement Score-CAM and SHAP with the same target layer, then compare "
            "maps across methods on identical scans.",
            "foot": "Status: Pending — not implemented",
        },
        {
            "icon": "⚖️",
            "title": "Pretrained baselines",
            "body": "AlexNet and pretrained VGG16 use frozen ImageNet features. "
            "If VGG16 weights are unavailable, its full network is trained from "
            "scratch and labeled as such. Both use the same Training/Testing "
            "folders and evaluation pipeline.",
            "foot": "; ".join(baseline_status_lines),
        },
        {
            "icon": "📈",
            "title": "Full evaluation suite",
            "body": "Export per-class probabilities to add ROC-AUC, PR curves and a "
            "reliability diagram.",
            "foot": "Status: Pending — needs a re-run",
        },
        {
            "icon": "🏥",
            "title": "External validation",
            "body": "Evaluate on a second institution's data with patient-level splitting "
            "and report the domain gap.",
            "foot": "Status: future work",
        },
        {
            "icon": "🧭",
            "title": "Uncertainty estimates",
            "body": "Add MC-dropout or temperature scaling so low-confidence scans can be "
            "escalated instead of silently predicted.",
            "foot": "Status: future work",
        },
        {
            "icon": "🖥️",
            "title": "DICOM support",
            "body": "Accept DICOM series with windowing metadata rather than exported JPGs.",
            "foot": "Status: future work",
        },
    ]
)

section("📜", "Educational and research disclaimer")
st.markdown(
    "This application is a **research and educational artefact**. It is not a medical "
    "device, has not been cleared or approved by any regulator, and must not be used "
    "for diagnosis, triage, treatment planning or any clinical decision. Predictions "
    "and saliency maps can be wrong, including confidently wrong, and are not a "
    "substitute for review by a qualified clinician. If you have a medical concern, "
    "consult a professional."
)

st.markdown("---")
st.markdown(f"- Dataset: [{DATASET_URL}]({DATASET_URL})")
st.caption("License: MIT. Model weights in `models/model_38` are used as-is.")
