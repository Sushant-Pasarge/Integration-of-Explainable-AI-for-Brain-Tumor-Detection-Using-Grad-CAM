"""Model Performance — measured results only, pending items clearly marked."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui import (
    disclaimer_banner,
    page_header,
    pending_panel,
    provenance,
    section,
    stats,
)
from src.config import DOCS_DIR, TRANSFER_RESULTS_DIR
from src.metrics import (
    CORRECT_PREDICTIONS,
    CUSTOM_CNN_RESULTS_DIR,
    EVAL_IMAGES,
    NOTEBOOK_REPORTED_ACCURACY_PCT,
    TEST_ACCURACY_PCT,
    TRANSFER_MODEL_INFO,
    TRAINING_RUN,
    load_custom_curve_evaluation,
    load_transfer_evaluation,
    per_class_metrics,
    summary_metrics,
    transfer_model_status,
)
from training.config import CLASS_DISPLAY_NAMES, CLASS_NAMES

page_header(
    "📊",
    "Model Performance",
    "The shipped Custom CNN results come from the executed training notebook. "
    "Its ROC-AUC and precision-recall metrics use a full test-set evaluation. "
    "VGG16 and AlexNet results are loaded only from completed local evaluations; "
    "in-progress or missing runs are labelled with their actual status.",
)
disclaimer_banner()

summary = summary_metrics()

stats(
    [
        {
            "label": "Test accuracy",
            "value": f"{TEST_ACCURACY_PCT}%",
            "sub": f"{CORRECT_PREDICTIONS} / {EVAL_IMAGES} held-out scans",
        },
        {
            "label": "Macro precision",
            "value": f"{summary['macro_precision']}%",
            "sub": "Unweighted mean over 4 classes",
        },
        {
            "label": "Macro recall",
            "value": f"{summary['macro_recall']}%",
            "sub": "Unweighted mean over 4 classes",
        },
        {
            "label": "Macro F1",
            "value": f"{summary['macro_f1']}%",
            "sub": "Harmonic mean of precision / recall",
        },
    ]
)

provenance(
    "Source: <code>notebooks/brain-tumor-classification-pytorch-99-3-test.ipynb</code> — "
    f"the notebook prints <strong>{NOTEBOOK_REPORTED_ACCURACY_PCT}%</strong> test accuracy on "
    f"{EVAL_IMAGES} images, and its rendered confusion matrix is saved verbatim to "
    "<code>docs/confusion_matrix.png</code>. Per-class precision/recall/F1 below are "
    "derived from those measured counts; the matrix rows sum to "
    f"{EVAL_IMAGES} and the diagonal to {CORRECT_PREDICTIONS}, reproducing the printed accuracy exactly."
)

section(
    "🎯",
    "Metric summary",
    "Accuracy is computed directly from the measured confusion matrix. Macro and "
    "support-weighted averages are derived from the same per-class counts.",
)
summary_df = pd.DataFrame(
    [
        {"Metric": "Accuracy", "Macro avg (%)": TEST_ACCURACY_PCT, "Weighted avg (%)": TEST_ACCURACY_PCT},
        {"Metric": "Precision", "Macro avg (%)": summary["macro_precision"], "Weighted avg (%)": summary["weighted_precision"]},
        {"Metric": "Recall", "Macro avg (%)": summary["macro_recall"], "Weighted avg (%)": summary["weighted_recall"]},
        {"Metric": "F1-score", "Macro avg (%)": summary["macro_f1"], "Weighted avg (%)": summary["weighted_f1"]},
    ]
)
st.dataframe(summary_df, hide_index=True, width="stretch")

section(
    "🧮",
    "Per-class precision, recall and F1",
    f"Support is the number of held-out scans per class in the {EVAL_IMAGES}-image evaluation split.",
)
per_class_df = pd.DataFrame(per_class_metrics()).drop(columns=["Folder"])
st.dataframe(per_class_df, hide_index=True, width="stretch")

section("🔲", "Confusion matrix")
cm_path = DOCS_DIR / "confusion_matrix.png"
if cm_path.exists():
    col_cm, col_read = st.columns([1.25, 1], gap="large")
    with col_cm:
        st.image(str(cm_path), caption="Measured confusion matrix — 656 held-out scans", width="stretch")
    with col_read:
        st.markdown("**Rows = true label, columns = predicted label.**")
        st.markdown(
            "- All 208 *No Tumor* scans were classified correctly.\n"
            "- 2 *Glioma* scans were predicted as *Meningioma*.\n"
            "- 1 *Pituitary* scan was predicted as *Meningioma*.\n"
            "- 1 *Meningioma* scan was predicted as *Pituitary*.\n"
            "- No off-diagonal errors exceed 2 images per cell."
        )
        st.caption(
            "Counts are transcribed from the notebook figure and cross-checked "
            "against the printed accuracy (652 / 656 = 99.39%)."
        )
else:
    pending_panel(
        "Confusion matrix image not found",
        "The notebook figure should be stored at docs/confusion_matrix.png.",
    )

section("📈", "Training loss and accuracy curves")
curves_path = DOCS_DIR / "training_curves.png"
if curves_path.exists():
    st.image(
        str(curves_path),
        caption="Training/validation loss (left) and accuracy (right) per epoch — saved from the training run",
        width="stretch",
    )
    st.caption(
        f"Curves span {TRAINING_RUN['epochs']} epochs. Validation loss shows several "
        "sharp spikes while training loss keeps decreasing — the shipped checkpoint "
        "(`models/model_38`) is the last one written by that run."
    )
else:
    pending_panel(
        "Training curves image not found",
        "The notebook figure should be stored at docs/training_curves.png.",
    )

section("📋", "Training configuration (as recorded in the notebook)")
config_df = pd.DataFrame(
    [
        {"Setting": key.replace("_", " ").capitalize(), "Value": str(value)}
        for key, value in TRAINING_RUN.items()
    ]
)
st.dataframe(config_df, hide_index=True, width="stretch")

section(
    "📋",
    "Per-epoch training history",
    "Recorded Custom CNN training and validation metrics. Accuracy values are "
    "percentages; the existing notebook logs loss to 4 decimal places and "
    "accuracy to 2 decimal places.",
)
epochs_path = CUSTOM_CNN_RESULTS_DIR / "epochs.csv"
if not epochs_path.is_file():
    st.info(
        "Run `python -m training.export_notebook_history` from the project root "
        "to export the notebook's captured training metrics. New training runs "
        "also write this CSV automatically."
    )
else:
    epochs_df = pd.read_csv(epochs_path)
    expected_epoch_columns = [
        "Epoch",
        "Training Loss",
        "Validation Loss",
        "Training Accuracy",
        "Validation Accuracy",
    ]
    if list(epochs_df.columns) != expected_epoch_columns:
        raise ValueError(
            f"Unexpected columns in {epochs_path}: {list(epochs_df.columns)}."
        )
    if epochs_df.empty:
        st.info("No completed training epochs are recorded in epochs.csv yet.")
    else:
        st.dataframe(epochs_df, hide_index=True, width="stretch")
        st.download_button(
            "Download epochs.csv",
            data=epochs_path.read_bytes(),
            file_name="epochs.csv",
            mime="text/csv",
        )
        history_plot_path = CUSTOM_CNN_RESULTS_DIR / "training_curves.png"
        if history_plot_path.is_file():
            st.image(
                str(history_plot_path),
                caption=(
                    "Training and validation loss (left) and accuracy (right) "
                    "by epoch."
                ),
                width="stretch",
            )
        else:
            st.warning(
                f"Training history plot not found at {history_plot_path}. "
                "Re-export the notebook history or run training again."
            )

section(
    "📈",
    "Custom CNN ROC-AUC and Precision–Recall",
    "One-vs-rest curves and metrics are computed from the shipped model's "
    "predicted probabilities on every image in Dataset/Testing.",
)
curve_evaluation = load_custom_curve_evaluation()
if curve_evaluation is None:
    st.info(
        "Run `python -m training.evaluate custom_cnn --checkpoint models/model_38` "
        "from the project root to generate the Custom CNN curves and CSV artifacts."
    )
else:
    average_precision = curve_evaluation["average_precision"]
    stats(
        [
            {
                "label": "Macro ROC-AUC",
                "value": f"{curve_evaluation['roc_auc_ovr_macro']:.4f}",
                "sub": "Unweighted mean across 4 classes",
            },
            {
                "label": "Macro average precision",
                "value": f"{average_precision['macro']:.4f}",
                "sub": "Unweighted mean across 4 classes",
            },
            {
                "label": "Evaluated images",
                "value": str(curve_evaluation["eval_images"]),
                "sub": "Complete Dataset/Testing folder",
            },
        ]
    )
    curve_rows = []
    for class_name in CLASS_NAMES:
        curve_rows.append(
            {
                "Class": CLASS_DISPLAY_NAMES[class_name],
                "ROC-AUC": round(curve_evaluation["roc_auc_ovr"][class_name], 4),
                "Average Precision": round(
                    average_precision["per_class"][class_name],
                    4,
                ),
            }
        )
    st.dataframe(pd.DataFrame(curve_rows), hide_index=True, width="stretch")

    roc_path = CUSTOM_CNN_RESULTS_DIR / "roc_auc.png"
    precision_recall_path = CUSTOM_CNN_RESULTS_DIR / "precision_recall.png"
    col_roc, col_pr = st.columns(2, gap="large")
    with col_roc:
        if roc_path.is_file():
            st.image(str(roc_path), caption="One-vs-rest ROC curves", width="stretch")
        else:
            st.error(f"ROC plot is missing: {roc_path}")
    with col_pr:
        if precision_recall_path.is_file():
            st.image(
                str(precision_recall_path),
                caption="One-vs-rest Precision–Recall curves",
                width="stretch",
            )
        else:
            st.error(f"Precision–Recall plot is missing: {precision_recall_path}")

    st.caption(
        "Probability matrix: results/transfer_learning/custom_cnn/"
        "prediction_probabilities.csv · True labels: "
        "results/transfer_learning/custom_cnn/true_labels.csv. "
        "These curves use all test images; the legacy accuracy and confusion "
        "matrix above are from the notebook's separate 656-image split."
    )

section("🧪", "Transfer and scratch baseline results")
for model_name, info in TRANSFER_MODEL_INFO.items():
    result = load_transfer_evaluation(model_name)
    if result is None:
        status = transfer_model_status(model_name)
        model_label = (
            f"{info['label']} (trained from scratch, not pretrained)"
            if model_name == "vgg16" and status.get("pretrained") is False
            else info["label"]
        )
        section("⏳", f"{model_label} · {status['status'].replace('_', ' ').title()}")
        message = status.get("message", "No completed evaluation is available.")
        if status["status"] in {"failed", "evaluation_failed"}:
            st.error(f"{message} {status.get('error', '')}")
        else:
            st.info(message)
        if status.get("pretrained_warning"):
            st.warning(status["pretrained_warning"])
        continue

    status = transfer_model_status(model_name)
    model_label = (
        f"{info['label']} (trained from scratch, not pretrained)"
        if model_name == "vgg16" and status.get("pretrained") is False
        else info["label"]
    )
    section(
        "✅",
        f"{model_label} · evaluated on {result['eval_images']} held-out scans",
    )
    if status.get("pretrained_warning"):
        st.warning(status["pretrained_warning"])
    stats(
        [
            {"label": "Test accuracy", "value": f"{result['accuracy'] * 100:.2f}%", "sub": "Testing folder"},
            {"label": "Macro precision", "value": f"{result['precision']['macro'] * 100:.2f}%", "sub": "4-class average"},
            {"label": "Macro recall", "value": f"{result['recall']['macro'] * 100:.2f}%", "sub": "4-class average"},
            {"label": "Macro F1", "value": f"{result['f1']['macro'] * 100:.2f}%", "sub": "4-class average"},
        ]
    )

    per_class = pd.DataFrame(result["per_class"])
    for metric in ("precision", "recall", "f1"):
        per_class[metric] = (per_class[metric] * 100).round(2)
    per_class = per_class.rename(
        columns={
            "class": "Class",
            "support": "Support",
            "precision": "Precision (%)",
            "recall": "Recall (%)",
            "f1": "F1-score (%)",
        }
    )
    st.dataframe(per_class, hide_index=True, width="stretch")

    matrix = pd.DataFrame(
        result["confusion_matrix"],
        index=result["class_names"],
        columns=result["class_names"],
    )
    st.markdown("**Confusion matrix · rows = true class, columns = predicted class**")
    st.dataframe(matrix, width="stretch")

    curves_path = TRANSFER_RESULTS_DIR / model_name / "training_curves.png"
    if curves_path.is_file():
        st.image(
            str(curves_path),
            caption=f"{info['label']} training and validation loss/accuracy by epoch",
            width="stretch",
        )

    confusion_path = TRANSFER_RESULTS_DIR / model_name / "confusion_matrix.png"
    if confusion_path.is_file():
        st.image(
            str(confusion_path),
            caption=f"{info['label']} confusion matrix from the Testing folder",
            width="stretch",
        )

