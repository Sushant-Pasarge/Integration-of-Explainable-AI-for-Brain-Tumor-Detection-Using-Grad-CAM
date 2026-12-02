"""Measured results for the trained checkpoint — no estimates, no placeholders.

Source of truth
---------------
``notebooks/brain-tumor-classification-pytorch-99-3-test.ipynb`` (the executed
Kaggle training run committed to this repository) prints::

    Best Model Test Accuracy: 99.39%      # 656 test images

and renders a confusion matrix figure, saved verbatim as
``docs/confusion_matrix.png``. The counts in ``CONFUSION_MATRIX`` below were
transcribed from that figure and verified three ways:

* the four rows sum to 656, the test-set size printed by the notebook;
* the diagonal sums to 652, and 652 / 656 = 99.39% — matching the printed
  accuracy exactly;
* every off-diagonal count is reproduced in the rendered notebook figure.

Per-class precision / recall / F1 here are **derived** from that measured
confusion matrix, not copied from elsewhere. Custom CNN ROC-AUC and
precision-recall results are loaded from a full ``Dataset/Testing`` evaluation.
VGG16 and AlexNet status/results are loaded from their training artifacts.
"""

from __future__ import annotations

import json

import numpy as np

from src.config import LABEL_ORDER, MODEL_CHECKPOINTS, TRANSFER_RESULTS_DIR
from src.utils import LABELS
from training.config import CLASS_NAMES

# Rows = truth, columns = prediction. Class order matches LABELS:
# No Tumor, Pituitary, Glioma, Meningioma.
CONFUSION_MATRIX = np.array(
    [
        [208, 0, 0, 0],  # No Tumor
        [0, 150, 0, 1],  # Pituitary
        [0, 0, 148, 2],  # Glioma
        [0, 1, 0, 146],  # Meningioma
    ],
    dtype=int,
)

EVAL_IMAGES = int(CONFUSION_MATRIX.sum())  # 656
CORRECT_PREDICTIONS = int(np.trace(CONFUSION_MATRIX))  # 652
TEST_ACCURACY_PCT = round(CORRECT_PREDICTIONS / EVAL_IMAGES * 100, 2)  # 99.39

# Value printed by the notebook; kept for the provenance note in the UI.
NOTEBOOK_REPORTED_ACCURACY_PCT = 99.39

# Training setup exactly as recorded in the notebook / saved curves.
TRAINING_RUN = {
    "epochs": 40,
    "batch_size": 32,
    "optimizer": "Adam",
    "learning_rate": "2e-4",
    "loss": "CrossEntropyLoss",
    "pretraining": "None — trained from scratch",
    "evaluation_split": "50% of the Kaggle Testing partition (656 images)",
    "hardware": "Kaggle GPU (CUDA)",
}

PENDING_METRICS = {
    "scorecam": "Score-CAM is not implemented in this application.",
    "shap": "SHAP explanations are not implemented in this application.",
}

CUSTOM_CNN_RESULTS_DIR = TRANSFER_RESULTS_DIR / "custom_cnn"


def load_custom_curve_evaluation() -> dict | None:
    """Load completed Custom CNN ROC-AUC and PR metrics from test evaluation."""
    path = CUSTOM_CNN_RESULTS_DIR / "eval_metrics.json"
    if not path.is_file():
        return None

    result = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "model",
        "status",
        "eval_images",
        "class_names",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc_ovr",
        "roc_auc_ovr_macro",
        "average_precision",
        "plots",
    }
    missing = required.difference(result)
    if missing:
        raise ValueError(
            f"Evaluation file {path} is missing fields: {sorted(missing)}."
        )
    if (
        result["model"] != "custom_cnn"
        or result["status"] != "complete"
        or result["eval_images"] <= 0
        or result["class_names"] != CLASS_NAMES
    ):
        raise ValueError(f"Evaluation file {path} is not a valid completed Custom CNN run.")

    average_precision = result["average_precision"]
    if (
        set(result["roc_auc_ovr"]) != set(CLASS_NAMES)
        or set(average_precision.get("per_class", {})) != set(CLASS_NAMES)
        or not np.isfinite(result["roc_auc_ovr_macro"])
        or not np.isfinite(average_precision.get("macro", np.nan))
    ):
        raise ValueError(f"Evaluation file {path} has incomplete curve metrics.")
    if not all(
        np.isfinite(value) for value in result["roc_auc_ovr"].values()
    ) or not all(
        np.isfinite(value) for value in average_precision["per_class"].values()
    ):
        raise ValueError(f"Evaluation file {path} contains invalid curve metrics.")
    if not {"roc_auc", "precision_recall"}.issubset(result["plots"]):
        raise ValueError(f"Evaluation file {path} is missing curve plot paths.")
    return result


def per_class_metrics() -> list[dict]:
    """Precision / recall / F1 / support per class, derived from the matrix."""
    cm = CONFUSION_MATRIX
    rows: list[dict] = []
    for i, label in enumerate(LABELS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            {
                "Class": label,
                "Folder": LABEL_ORDER[i],
                "Precision (%)": round(precision * 100, 2),
                "Recall (%)": round(recall * 100, 2),
                "F1-score (%)": round(f1 * 100, 2),
                "Support": int(cm[i, :].sum()),
                "Correct": tp,
            }
        )
    return rows


def summary_metrics() -> dict:
    """Accuracy, macro and support-weighted averages derived from the matrix."""
    rows = per_class_metrics()
    total_support = sum(r["Support"] for r in rows)
    macro_p = np.mean([r["Precision (%)"] for r in rows])
    macro_r = np.mean([r["Recall (%)"] for r in rows])
    macro_f1 = np.mean([r["F1-score (%)"] for r in rows])
    weighted_p = sum(r["Precision (%)"] * r["Support"] for r in rows) / total_support
    weighted_r = sum(r["Recall (%)"] * r["Support"] for r in rows) / total_support
    weighted_f1 = sum(r["F1-score (%)"] * r["Support"] for r in rows) / total_support
    return {
        "accuracy": TEST_ACCURACY_PCT,
        "macro_precision": round(float(macro_p), 2),
        "macro_recall": round(float(macro_r), 2),
        "macro_f1": round(float(macro_f1), 2),
        "weighted_precision": round(float(weighted_p), 2),
        "weighted_recall": round(float(weighted_r), 2),
        "weighted_f1": round(float(weighted_f1), 2),
        "eval_images": EVAL_IMAGES,
        "correct": CORRECT_PREDICTIONS,
    }


def class_support() -> list[dict]:
    """Per-class evaluation support and accuracy, from the measured matrix."""
    rows = per_class_metrics()
    for row in rows:
        row["Class accuracy (%)"] = round(row["Correct"] / row["Support"] * 100, 2)
    return rows


TRANSFER_MODEL_INFO = {
    "vgg16": {
        "label": "VGG16",
        "backbone": "TorchVision VGG16 ImageNet features + global-average-pooling head",
    },
    "alexnet": {
        "label": "AlexNet",
        "backbone": "TorchVision AlexNet ImageNet features + global-average-pooling head",
    },
}


def load_transfer_evaluation(model_name: str) -> dict | None:
    """Return a completed, persisted evaluation; never invent missing values."""
    if model_name not in TRANSFER_MODEL_INFO:
        raise ValueError(f"Unknown transfer-learning model: {model_name}")
    status_path = TRANSFER_RESULTS_DIR / model_name / "status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("model") != model_name or not status.get("status"):
            raise ValueError(f"Status file {status_path} is malformed.")
        if status["status"] != "complete":
            return None

    path = TRANSFER_RESULTS_DIR / model_name / "eval_metrics.json"
    if not path.is_file():
        return None

    result = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "model",
        "status",
        "eval_images",
        "class_names",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "per_class",
        "confusion_matrix",
    }
    missing = required.difference(result)
    if missing:
        raise ValueError(
            f"Evaluation file {path} is missing fields: {sorted(missing)}."
        )
    if result["model"] != model_name or result["status"] != "complete":
        raise ValueError(f"Evaluation file {path} is not a completed {model_name} run.")
    if result["eval_images"] <= 0 or result["class_names"] != sorted(LABEL_ORDER):
        raise ValueError(f"Evaluation file {path} has invalid test-set metadata.")
    if len(result["confusion_matrix"]) != len(LABELS):
        raise ValueError(f"Evaluation file {path} has an invalid confusion matrix.")
    return result


def transfer_model_status(model_name: str) -> dict:
    """Read the real training/evaluation status for a transfer model."""
    if model_name not in TRANSFER_MODEL_INFO:
        raise ValueError(f"Unknown transfer-learning model: {model_name}")
    status_path = TRANSFER_RESULTS_DIR / model_name / "status.json"
    status = {}
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("model") != model_name or not status.get("status"):
            raise ValueError(f"Status file {status_path} is malformed.")

    result = load_transfer_evaluation(model_name)
    if result is not None:
        completed_status = {
            "model": model_name,
            "status": "complete",
            "message": f"Evaluated on {result['eval_images']} held-out scans.",
        }
        for key in ("pretrained", "training_mode", "pretrained_warning"):
            if key in status:
                completed_status[key] = status[key]
        if completed_status.get("pretrained") is False:
            completed_status["message"] = (
                f"Evaluated on {result['eval_images']} held-out scans. "
                "VGG16 was trained from scratch, not pretrained."
            )
            if completed_status.get("pretrained_warning"):
                completed_status["message"] += (
                    f" {completed_status['pretrained_warning']}"
                )
        return completed_status

    if status:
        if status["status"] == "complete":
            return {
                **status,
                "model": model_name,
                "status": "evaluation_missing",
                "message": "Training is marked complete, but evaluation metrics are missing.",
            }
        status.setdefault(
            "message",
            {
                "preparing_data": "Checking dataset folders and preparing train/validation splits.",
                "loading_pretrained_weights": (
                    "Downloading or loading the official pretrained model weights."
                ),
                "extracting_features": (
                    "Caching frozen ImageNet features before classifier training."
                ),
                "training": (
                    "Training was started but has not reached evaluation. "
                    "If no training process is active, rerun the model."
                ),
                "evaluation_pending": (
                    "Training completed; held-out evaluation has not completed."
                ),
                "evaluating": (
                    "Held-out evaluation was started but has not completed. "
                    "If no evaluation process is active, rerun evaluation."
                ),
                "loading_pretrained_weights": "Loading ImageNet pretrained weights.",
            }.get(status["status"], f"Last recorded status: {status['status']}."),
        )
        if status.get("pretrained") is False:
            status["message"] = (
                "VGG16 is being trained from scratch, not pretrained."
            )
            if status.get("pretrained_warning"):
                status["message"] += f" {status['pretrained_warning']}"
        if status["status"] == "extracting_features":
            completed = status.get("feature_batches_completed")
            total = status.get("feature_batches_total")
            if completed is not None and total is not None:
                split_name = status.get("current_split", "dataset")
                status["message"] = (
                    f"Extracting {split_name} features: {completed}/{total} batches."
                )
        elif status["status"] == "training":
            completed = status.get("epochs_completed", 0)
            total = status.get("max_epochs", 0)
            if total:
                status["message"] = f"Training epoch {completed}/{total} completed."
        return status
    if MODEL_CHECKPOINTS[model_name].is_file():
        return {
            "model": model_name,
            "status": "evaluation_pending",
            "message": "Checkpoint exists; held-out evaluation has not completed.",
        }
    return {
        "model": model_name,
        "status": "not_trained",
        "message": "Training has not started.",
    }


def comparison_models() -> list[dict]:
    """Build model comparison rows from recorded Custom CNN and baseline results."""
    custom = summary_metrics()
    custom_evaluation = load_custom_curve_evaluation()
    rows = [
        {
            "Model": "Custom CNN (this project)",
            "Backbone": "MyModel — 4 conv blocks + FC head",
            "Pretrained": "No — trained from scratch",
            "Input": "224×224 RGB",
            "Test accuracy (%)": (
                round(custom_evaluation["accuracy"] * 100, 2)
                if custom_evaluation is not None
                else TEST_ACCURACY_PCT
            ),
            "Macro Precision (%)": (
                round(custom_evaluation["precision"]["macro"] * 100, 2)
                if custom_evaluation is not None
                else custom["macro_precision"]
            ),
            "Macro Recall (%)": (
                round(custom_evaluation["recall"]["macro"] * 100, 2)
                if custom_evaluation is not None
                else custom["macro_recall"]
            ),
            "Macro F1 (%)": (
                round(custom_evaluation["f1"]["macro"] * 100, 2)
                if custom_evaluation is not None
                else custom["macro_f1"]
            ),
            "Test images": (
                custom_evaluation["eval_images"]
                if custom_evaluation is not None
                else EVAL_IMAGES
            ),
            "Status": "Evaluated",
        }
    ]
    for model_name, info in TRANSFER_MODEL_INFO.items():
        result = load_transfer_evaluation(model_name)
        status = transfer_model_status(model_name)
        trained_from_scratch = (
            model_name == "vgg16" and status.get("pretrained") is False
        )
        if result is not None:
            display_status = "Completed"
        elif status["status"] in {
            "failed",
            "evaluation_failed",
            "evaluation_missing",
        }:
            display_status = "Failed"
        elif status["status"] == "not_trained":
            display_status = "Not Started"
        else:
            display_status = "Training"
        rows.append(
            {
                "Model": (
                    f"{info['label']} (trained from scratch)"
                    if trained_from_scratch
                    else info["label"]
                ),
                "Backbone": (
                    "VGG16 randomly initialized; full network trained on MRI data"
                    if trained_from_scratch
                    else info["backbone"]
                ),
                "Pretrained": (
                    "No — trained from scratch"
                    if trained_from_scratch
                    else "ImageNet, frozen feature extractor"
                ),
                "Input": "224×224 RGB, ImageNet normalisation",
                "Test accuracy (%)": (
                    round(result["accuracy"] * 100, 2) if result else None
                ),
                "Macro Precision (%)": (
                    round(result["precision"]["macro"] * 100, 2) if result else None
                ),
                "Macro Recall (%)": (
                    round(result["recall"]["macro"] * 100, 2) if result else None
                ),
                "Macro F1 (%)": (
                    round(result["f1"]["macro"] * 100, 2) if result else None
                ),
                "Test images": result["eval_images"] if result else None,
                "Status": display_status,
            }
        )
    return rows
