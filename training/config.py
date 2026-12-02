"""Experiment configuration for the standalone training and evaluation pipeline.

Reproducibility knobs (seed, epochs, learning rate, split ratio) are all in one
place. Every other module reads from this module, so a single environment
variable can reproduce any past run. Nothing here starts any process, creates
any tensor, or modifies the existing project files.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from src.config import MODEL_CHECKPOINTS, ROOT, TRANSFER_RESULTS_DIR

# --- Project layout ---------------------------------------------------------

# This pipeline shares the app's model and result paths without changing the
# shipped Custom CNN checkpoint.
PROJECT_ROOT = ROOT
DATASET_DIR = PROJECT_ROOT / "Dataset"
TRAINING_DIR = DATASET_DIR / "Training"
TESTING_DIR = DATASET_DIR / "Testing"

# --- Reproducibility ------------------------------------------------------

SEED = int(os.environ.get("SEED", "42"))
MANUAL_SEED = SEED  # used for torch.manual_seed / cuda manual seed

# --- Data -----------------------------------------------------------------

# The user's dataset already ships with its own Training / Testing folders,
# each containing the four class sub-folders. We split *only* the Training
# folder into train/val (80/20). The Testing folder is held out completely and
# is used ONLY by the evaluation script.
VAL_SPLIT = 0.2
# Class order must match the user's requirement exactly.
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

# The shipped notebook checkpoint has five output neurons despite training on
# four labels. Its first four outputs follow the notebook's set-derived order;
# the fifth output never represented a dataset class.
LEGACY_CUSTOM_OUTPUT_CLASS_NAMES = [
    "notumor",
    "pituitary",
    "glioma",
    "meningioma",
]

# --- Model -----------------------------------------------------------------

# The custom CNN is trained from scratch. VGG16 and AlexNet use ImageNet
# pretrained weights by default; VGG16 falls back to scratch training if its
# weights cannot be downloaded. Each model has a four-class output head.
MODELS = {
    "custom_cnn": "train_custom_cnn",
    "vgg16": "build_vgg16",
    "alexnet": "build_alexnet",
}

# --- Training ---------------------------------------------------------------

EPOCHS = int(os.environ.get("EPOCHS", "12"))
LEARNING_RATE = float(os.environ.get("LR", "1e-3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
PATIENCE = int(os.environ.get("PATIENCE", "4"))

# Weight decay for Adam. Set via env var LR schedules are handled separately.
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))

# AMP / mixed precision: ~60% faster on supported GPUs, transparent on CPU.
USE_AMP = os.environ.get("USE_AMP", "1") not in {"0", "false", "False"}

# Device selection (requirement: GPU when available, otherwise CPU).
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Output -----------------------------------------------------------------

CHECKPOINT_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = TRANSFER_RESULTS_DIR
PLOTS_DIR = RESULTS_DIR
EVAL_DIR = RESULTS_DIR
TRAINING_CHECKPOINTS = {
    **MODEL_CHECKPOINTS,
    "custom_cnn": PROJECT_ROOT / "models" / "custom_cnn_retrained.pth",
}
BEST_CHECKPOINT = TRAINING_CHECKPOINTS["vgg16"]

# Required for a deterministic CPU path; tokenizers / CUDA libraries may need
# their own seeds but torch's are fully covered here.
PYTHONHASHSEED = SEED

# ---------------------------------------------------------------------------
# Helper: resolve a checkpoint path given a run folder.
# ---------------------------------------------------------------------------


def checkpoint_path(model_name: str) -> Path:
    """Return the app checkpoint path for a supported model."""
    try:
        return TRAINING_CHECKPOINTS[model_name]
    except KeyError as exc:
        raise ValueError(f"Unknown model: {model_name}") from exc


def model_results_dir(model_name: str) -> Path:
    """Return the persistent results folder for one transfer-learning model."""
    if model_name not in {"vgg16", "alexnet"}:
        raise ValueError(f"Unknown transfer-learning model: {model_name}")
    return RESULTS_DIR / model_name
