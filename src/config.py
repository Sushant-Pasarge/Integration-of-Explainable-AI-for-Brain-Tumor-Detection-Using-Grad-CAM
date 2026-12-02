"""Shared configuration for the Brain MRI research dashboard.

Everything here describes the *existing* project: paths, class labels, the
model checkpoint, links and the educational disclaimer. No medical claims.
"""

from __future__ import annotations

from pathlib import Path

import torch

from src.utils import LABELS

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model_38"
MODEL_CHECKPOINTS = {
    "custom_cnn": MODEL_PATH,
    "vgg16": ROOT / "models" / "vgg16_brain_mri.pth",
    "alexnet": ROOT / "models" / "alexnet_brain_mri.pth",
}
TRANSFER_RESULTS_DIR = ROOT / "results" / "transfer_learning"
SAMPLE_DIR = ROOT / "sample"
DOCS_DIR = ROOT / "docs"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_VERSION = "model_38"

APP_TITLE = "Brain MRI Tumor Classifier"
APP_TAGLINE = "PyTorch CNN with Grad-CAM explainability"

DATASET_URL = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset"
DATASET_NAME = "Brain Tumor MRI Dataset (Kaggle, Masoud Nickparvar)"

# Dataset folder names as used by the training notebook's label mapping
# (labels come from the parent directory name, lower-cased).
LABEL_ORDER = ["notumor", "pituitary", "glioma", "meningioma"]

INPUT_SIZE = (224, 224)
NORMALIZATION = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

# Transforms used while training, as recorded in the training notebook.
TRAIN_AUGMENTATIONS = [
    "RandomHorizontalFlip",
    "RandomVerticalFlip",
    "RandomRotation(10°)",
    "Resize(224×224)",
    "ToTensor()",
    "ImageNet normalization",
]

# Transforms used at inference time (see src/inference.py).
INFERENCE_TRANSFORMS = [
    "Resize(224×224)",
    "ToTensor()",
    "ImageNet normalization",
]

CLASS_DESCRIPTIONS = {
    "No Tumor": "Healthy brain tissue. No tumor detected in the scan.",
    "Pituitary": "Tumor in the pituitary gland (base of the brain). Often benign.",
    "Glioma": "Tumor arising from glial cells. Can be aggressive; needs urgent review.",
    "Meningioma": "Tumor of the meninges (brain's protective layers). Usually slow-growing.",
}

DISCLAIMER = (
    "<strong>Educational and research use only</strong> — this dashboard is not a "
    "medical device. Predictions must not be used for diagnosis or treatment "
    "decisions. Always consult a qualified clinician for any medical concern."
)

DISCLAIMER_SHORT = "For educational and research use only. Not a medical device."

SUPPORTED_CLASSES = [
    {
        "label": label,
        "index": index,
        "description": CLASS_DESCRIPTIONS[label],
    }
    for index, label in enumerate(LABELS)
]
