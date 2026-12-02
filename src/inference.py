"""Model loading, cached inference, Grad-CAM and PDF helpers."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.config import (
    DEVICE,
    LABEL_ORDER,
    MODEL_CHECKPOINTS,
    MODEL_PATH,
    MODEL_VERSION,
    NORMALIZATION,
    SAMPLE_DIR,
)
from src.model import get_gradcam_target_layer, load_model
from src.utils import compute_gradcam_maps, make_pdf_report, predict_with_probs
from training.config import CLASS_NAMES as TRAIN_CLASS_NAMES
from training.models import feature_extractor, resolve_model

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZATION["mean"], std=NORMALIZATION["std"]),
    ]
)


@st.cache_resource(show_spinner="Loading model…")
def get_model(model_name: str = "custom_cnn"):
    if model_name == "custom_cnn":
        return load_model(str(MODEL_PATH), DEVICE)
    if model_name not in {"vgg16", "alexnet"}:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint_path = MODEL_CHECKPOINTS[model_name]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"{model_name} checkpoint not found at {checkpoint_path}. "
            "Train and evaluate the model before selecting it."
        )
    model = resolve_model(
        model_name,
        num_classes=len(TRAIN_CLASS_NAMES),
        pretrained=False,
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        if checkpoint.get("model_name", model_name) != model_name:
            raise ValueError(f"Checkpoint at {checkpoint_path} is not {model_name}.")
        if checkpoint.get("class_names", TRAIN_CLASS_NAMES) != TRAIN_CLASS_NAMES:
            raise ValueError("Checkpoint class order does not match the dataset.")
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def available_prediction_models() -> list[str]:
    """Return models whose checkpoints can actually be loaded for prediction."""
    return [
        "custom_cnn",
        *(
            model_name
            for model_name in ("vgg16", "alexnet")
            if MODEL_CHECKPOINTS[model_name].is_file()
        ),
    ]


@st.cache_data(show_spinner=False)
def list_sample_images() -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            out.append((path.name, path.read_bytes()))
    return out


def preprocess(image: Image.Image) -> torch.Tensor:
    return TRANSFORM(image).unsqueeze(0)


def to_pil(data: bytes) -> Image.Image:
    return Image.open(BytesIO(data)).convert("RGB")


@st.cache_data(show_spinner="Analyzing scan…", max_entries=8)
def analyze(mri_bytes: bytes, model_name: str = "custom_cnn"):
    """One forward + Grad-CAM pass.

    Returns ``(image, top_idx, probs, gradcam_overlay, gradcam_heatmap)``.
    """
    image = to_pil(mri_bytes)
    model = get_model(model_name)
    tensor = preprocess(image).to(DEVICE)
    _, model_probs = predict_with_probs(model, tensor, DEVICE)
    if model_name == "custom_cnn":
        probs = model_probs
        top_idx = int(probs.argmax())
        cam_class = top_idx
        target_layer = get_gradcam_target_layer(model)
    else:
        display_to_training_order = [
            TRAIN_CLASS_NAMES.index(name) for name in LABEL_ORDER
        ]
        probs = model_probs[display_to_training_order]
        top_idx = int(probs.argmax())
        cam_class = display_to_training_order[top_idx]
        target_layer = feature_extractor(model)
        if target_layer is None:
            raise RuntimeError(f"No Grad-CAM target layer is available for {model_name}.")
    overlay, heatmap = compute_gradcam_maps(
        model, tensor, target_layer, cam_class, image
    )
    return image, int(top_idx), probs, overlay, heatmap


@st.cache_data(show_spinner=False, max_entries=8)
def build_pdf(
    mri_bytes: bytes,
    predicted_label: str,
    probabilities_tuple: tuple,
    model_name: str = "custom_cnn",
) -> bytes:
    image, _, _, gradcam_overlay, _ = analyze(mri_bytes, model_name)
    return make_pdf_report(
        original_image=image,
        heatmap_image=gradcam_overlay,
        predicted_label=predicted_label,
        probabilities=np.asarray(probabilities_tuple),
        model_version=MODEL_VERSION,
    )
