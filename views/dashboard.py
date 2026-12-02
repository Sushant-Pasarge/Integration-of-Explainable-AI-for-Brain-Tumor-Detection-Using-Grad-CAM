"""Dashboard — project introduction, objectives, classes, model overview."""

from __future__ import annotations

import streamlit as st

from components.ui import (
    cards,
    chips,
    disclaimer_banner,
    page_header,
    section,
    stats,
    transfer_model_status_cards,
)
from src.config import (
    DATASET_NAME,
    DATASET_URL,
    SUPPORTED_CLASSES,
    TRAIN_AUGMENTATIONS,
)
from src.metrics import (
    EVAL_IMAGES,
    TEST_ACCURACY_PCT,
    TRAINING_RUN,
    load_custom_curve_evaluation,
    summary_metrics,
)
from src.model import count_parameters

page_header(
    "🧠",
    "Brain MRI Tumor Classification",
    "A research dashboard around a PyTorch convolutional network that classifies "
    "brain MRI scans into four categories and explains every prediction with "
    "Grad-CAM. Built for study, experimentation and transparent reporting — not "
    "for clinical use.",
    eyebrow="AI research dashboard",
)
disclaimer_banner()

summary = summary_metrics()
params_millions = count_parameters() / 1_000_000

stats(
    [
        {"label": "Task", "value": "4-class", "sub": "Single-label MRI classification"},
        {"label": "Test accuracy", "value": f"{TEST_ACCURACY_PCT}%", "sub": f"Measured on {EVAL_IMAGES} held-out scans"},
        {"label": "Parameters", "value": f"{params_millions:.2f} M", "sub": "Trained from scratch, ~11 MB checkpoint"},
        {"label": "Explainability", "value": "Grad-CAM", "sub": "Last BatchNorm layer (bn4)"},
    ]
)

section(
    "⚖️",
    "VGG16 and AlexNet model comparison",
    "Live run status and progress are shown below; accuracy, precision, recall and "
    "F1 appear only after held-out evaluation is complete.",
)
transfer_model_status_cards()

section(
    "📖",
    "Project introduction",
)
st.markdown(
    "Brain tumour classification from magnetic resonance imaging is a widely used "
    "benchmark for medical image analysis, and a demanding one: classes overlap "
    "visually, scanners differ, and a wrong answer is costly. This dashboard wraps "
    "a compact convolutional network trained on the public "
    f"[{DATASET_NAME}]({DATASET_URL}) into a reproducible research interface. "
    "Alongside the prediction it exposes the full probability distribution and a "
    "Grad-CAM saliency map, so the reasoning behind each output can be inspected "
    "rather than trusted blindly.\n\n"
    "The application is deliberately honest about its evidence: measured results "
    "from the training notebook and completed VGG16/AlexNet evaluations are shown "
    "as measurements; unfinished runs retain their current status. Unimplemented "
    "methods such as Score-CAM and SHAP remain marked **Pending**."
)

section("🎯", "Project objectives")
cards(
    [
        {
            "icon": "🎯",
            "title": "Accurate 4-class classification",
            "body": "Separate No Tumor, Pituitary, Glioma and Meningioma scans with a "
            "lightweight CNN that runs on CPU in a standard Streamlit app.",
        },
        {
            "icon": "🔍",
            "title": "Transparent predictions",
            "body": "Return calibrated-looking probability breakdowns and a Grad-CAM "
            "map for every scan, so a prediction can be challenged, not just accepted.",
        },
        {
            "icon": "📊",
            "title": "Honest reporting",
            "body": "Report only measured metrics, with provenance. Mark untrained "
            "models and unimplemented methods as Pending instead of filling gaps.",
        },
        {
            "icon": "🧪",
            "title": "Research-ready workflow",
            "body": "Upload → predict → explain → export a PDF, with sample scans and "
            "a dataset view for quick experiments.",
        },
    ],
    columns=2,
)

section(
    "🏷️",
    "Supported tumor classes",
    "Four mutually exclusive labels. The checkpoint's final layer has one output per "
    "displayed class; the softmax probabilities always sum to 100%.",
)
cards(
    [
        {
            "icon": "⚪" if item["label"] == "No Tumor" else "🔴",
            "title": f'{item["label"]} <span class="badge badge-info">class {item["index"]}</span>',
            "body": item["description"],
        }
        for item in SUPPORTED_CLASSES
    ],
    columns=2,
)

section("🏗️", "Model and explainability overview")
col_arch, col_xai = st.columns([1.1, 1], gap="large")

with col_arch:
    st.markdown("**Architecture — `src/model.py` (unchanged)**")
    st.markdown(
        "| Stage | Configuration |\n"
        "| --- | --- |\n"
        "| Input | 224×224 RGB, ImageNet normalisation |\n"
        "| Conv block 1 | Conv2d(3→32, k=4) → BatchNorm → ReLU → MaxPool(3,3) |\n"
        "| Conv block 2 | Conv2d(32→64, k=4) → BatchNorm → ReLU → MaxPool(3,3) |\n"
        "| Conv block 3 | Conv2d(64→128, k=4) → BatchNorm → ReLU → MaxPool(3,2) |\n"
        "| Conv block 4 | Conv2d(128→128, k=4) → BatchNorm → ReLU |\n"
        "| Head | Flatten → FC(4608→512) → ReLU → Dropout(0.5) → FC(512→classes) |\n"
        f"| Weights | `models/model_38` · {params_millions:.2f} M parameters |\n"
    )
    st.caption(
        f"Training run: {TRAINING_RUN['optimizer']} @ lr {TRAINING_RUN['learning_rate']}, "
        f"{TRAINING_RUN['loss']}, batch size {TRAINING_RUN['batch_size']}, "
        f"{TRAINING_RUN['epochs']} epochs, {TRAINING_RUN['evaluation_split']}."
    )

with col_xai:
    st.markdown("**Grad-CAM explainability**")
    st.markdown(
        "Each prediction is explained with Grad-CAM on the last BatchNorm layer "
        "(`bn4`). The gradient of the predicted class score weights the final "
        "feature maps, and the result is upsampled over the scan. Warm regions "
        "pushed the class score up; cool regions did not.\n\n"
        "The map is a **post-hoc saliency approximation**, not a segmentation of "
        "the tumour and not a clinical finding."
    )
    st.markdown("**Preprocessing**")
    chips(TRAIN_AUGMENTATIONS)
    st.caption(
        f"Macro F1 on the evaluation split: **{summary['macro_f1']}%** — derived "
        "from the measured confusion matrix."
    )

curve_evaluation = load_custom_curve_evaluation()
if curve_evaluation is not None:
    curve_status = "Available"
    curve_badge_kind = "ok"
    curve_body = (
        "Notebook accuracy, per-class precision/recall/F1 and confusion matrix "
        f"({EVAL_IMAGES} scans). Full-test ROC-AUC "
        f"{curve_evaluation['roc_auc_ovr_macro']:.3f} and macro average precision "
        f"{curve_evaluation['average_precision']['macro']:.3f} "
        f"({curve_evaluation['eval_images']} scans)."
    )
else:
    curve_status = "Evaluation needed"
    curve_badge_kind = "pending"
    curve_body = (
        "Notebook accuracy, per-class precision/recall/F1 and confusion matrix "
        f"({EVAL_IMAGES} scans). Run the documented Custom CNN evaluation to "
        "generate ROC-AUC and precision-recall curves."
    )

section("✨", "Feature overview")
cards(
    [
        {
            "icon": "🔬",
            "title": "Interactive detection",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "Upload a JPG/PNG scan or load one of the bundled samples, then "
            "get a class prediction with a confidence band and an out-of-distribution warning.",
        },
        {
            "icon": "📊",
            "title": "Probability breakdown",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "All four softmax probabilities are displayed, so near-ties and "
            "ambiguous scans are visible instead of hidden behind the top label.",
        },
        {
            "icon": "🔥",
            "title": "Grad-CAM heatmap",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "A saliency map computed from the same forward pass, overlaid on "
            "the MRI and available on its own on the Explainable AI page.",
        },
        {
            "icon": "📄",
            "title": "PDF report",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "One-click export containing the scan, heatmap, prediction, "
            "per-class probabilities, timestamp and disclaimer.",
        },
        {
            "icon": "🧠",
            "title": "Explainable AI lab",
            "badge": "Partially available",
            "badge_kind": "pending",
            "body": "Original, heatmap and overlay side by side. Score-CAM and SHAP "
            "are explicitly marked Pending — they are not implemented.",
        },
        {
            "icon": "⚖️",
            "title": "Model comparison",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "Compare the Custom CNN with VGG16 and AlexNet. Transfer-model "
            "cards show live status, training progress and measured evaluation metrics.",
        },
        {
            "icon": "🧮",
            "title": "Measured performance",
            "badge": curve_status,
            "badge_kind": curve_badge_kind,
            "body": curve_body,
        },
        {
            "icon": "🗂️",
            "title": "Dataset explorer",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "Class list, preprocessing pipeline, per-class evaluation support "
            "and the bundled sample scans.",
        },
        {
            "icon": "ℹ️",
            "title": "Project dossier",
            "badge": "Available",
            "badge_kind": "ok",
            "body": "Problem statement, methodology, technology stack, limitations and "
            "future scope in one place.",
        },
    ],
    columns=3,
)

section("🚀", "Start here")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.page_link("views/tumor_detection.py", label="Run a prediction", icon="🔬")
with col_b:
    st.page_link("views/model_performance.py", label="Read the measured results", icon="📊")
with col_c:
    st.page_link("views/about.py", label="About this project", icon="ℹ️")

st.markdown("---")
st.caption(f"Dataset: {DATASET_URL}")
