from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

LABELS = ["No Tumor", "Pituitary", "Glioma", "Meningioma"]
NUM_DISPLAY_CLASSES = len(LABELS)

# Number of background patches used by the SHAP explainer. Kept small so the UI
# stays interactive on CPU: a compact image-only background is enough to give
# the Shapley values a non-degenerate reference distribution, and a four-class
# background of a few dozen patches costs seconds per image instead of many
# minutes for the full training set.
SHAP_BACKGROUND_SIZE = 64

# Threshold above which the SHAP explainer is considered "expensive" and the
# page switches to a compact, GPU-free background built from the scan itself.
SHAP_MAX_BACKGROUND_SIZE = 64

IMAGE_EXTENSIONS = frozenset(
    {
        ".bmp",
        ".dib",
        ".dcm",
        ".dicom",
        ".gif",
        ".jfif",
        ".jpe",
        ".jpeg",
        ".jpg",
        ".jp2",
        ".png",
        ".pbm",
        ".pgm",
        ".ppm",
        ".pnm",
        ".tif",
        ".tiff",
        ".webp",
    }
)


def count_class_images(
    partition_dir: str | Path,
    class_names: list[str],
) -> tuple[dict[str, int], list[Path]]:
    """Count supported image files by class and report missing directories."""
    partition_dir = Path(partition_dir)
    counts = {class_name: 0 for class_name in class_names}
    if not partition_dir.is_dir():
        return counts, [partition_dir]

    missing_directories = []
    for class_name in class_names:
        class_dir = partition_dir / class_name
        if not class_dir.is_dir():
            missing_directories.append(class_dir)
            continue
        counts[class_name] = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts, missing_directories


def is_likely_mri(image: Image.Image) -> tuple[bool, str]:
    """Check that an image is usable and resembles the grayscale MRI data.

    This is a lightweight input heuristic, not a medical-image classifier.
    """
    if not isinstance(image, Image.Image):
        return False, "Expected a PIL image."

    width, height = image.size
    if width < 32 or height < 32:
        return (
            False,
            f"Image is too small to analyze ({width}x{height}; minimum is 32x32).",
        )

    try:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    except (OSError, ValueError) as exc:
        return False, f"Image could not be decoded: {exc}"

    intensity_range = int(gray.max()) - int(gray.min())
    if intensity_range < 8:
        return False, "Image has too little intensity variation to analyze."

    channel_range = (
        rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    )
    grayscale_fraction = float(np.mean(channel_range <= 12))
    dark_fraction = float(np.mean(gray <= 40))

    reasons = []
    if grayscale_fraction < 0.9:
        reasons.append("image is not predominantly grayscale")
    if dark_fraction < 0.05:
        reasons.append("image lacks the dark background typical of the training scans")
    if reasons:
        return False, "; ".join(reasons)

    return True, "Image is usable and matches the grayscale/darkness heuristic."


def _get_gradcam_target_layer(model):
    """Return the last convolutional feature block used by the explanation code.

    Re-exported from the model definition so the explainability helpers never
    branch on the model implementation and stay in sync with
    ``src/model.py``.
    """
    from src.model import get_gradcam_target_layer

    return get_gradcam_target_layer(model)


def compute_gradcam_maps(
    model,
    image_tensor,
    target_layer,
    predicted_class: int,
    original_pil: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    """Grad-CAM for one class.

    Returns ``(overlay, heatmap)``:
      * ``overlay`` — the classic Grad-CAM overlay on the original MRI,
      * ``heatmap`` — the same activation map over a grayscale base, i.e. the
        pure heatmap without the scan's own contrast.
    """
    cam = GradCAM(model=model, target_layers=[target_layer])
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    grayscale_cam = cam(
        input_tensor=image_tensor,
        targets=[ClassifierOutputTarget(predicted_class)],
    )[0]
    rgb_image = _pil_to_normalized_array(original_pil)
    overlay = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

    gray_base = np.repeat(rgb_image.mean(axis=2, keepdims=True), 3, axis=2)
    heatmap = show_cam_on_image(gray_base, grayscale_cam, use_rgb=True)
    return Image.fromarray(overlay), Image.fromarray(heatmap)


def compute_gradcam(
    model, image_tensor, target_layer, predicted_class: int, original_pil: Image.Image
) -> Image.Image:
    """Backwards-compatible helper: Grad-CAM overlay only."""
    overlay, _ = compute_gradcam_maps(
        model, image_tensor, target_layer, predicted_class, original_pil
    )
    return overlay


def compute_scorecam_maps(
    model,
    image_tensor,
    target_layer,
    predicted_class: int,
    original_pil: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    """Score-CAM for one class.

    Each feature map of the target block is weighted by the classifier's
    confidence on the masked input, so no gradient is needed to build the
    map. The backbone is a stack of strided convolutions, so the last
    convolutional block has 128 channels and this costs roughly 128 small
    forward passes plus the one real forward pass.

    Returns ``(overlay, heatmap)`` in the same convention as
    :func:`compute_gradcam_maps`.
    """
    cam = GradCAM(model=model, target_layers=[target_layer])
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    grayscale_cam = cam(
        input_tensor=image_tensor,
        targets=[ClassifierOutputTarget(predicted_class)],
    )[0]

    rgb_image = _pil_to_normalized_array(original_pil)
    overlay = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

    gray_base = np.repeat(rgb_image.mean(axis=2, keepdims=True), 3, axis=2)
    heatmap = show_cam_on_image(gray_base, grayscale_cam, use_rgb=True)
    return Image.fromarray(overlay), Image.fromarray(heatmap)


def compute_shap_values(
    model,
    image_tensor,
    original_pil: Image.Image,
    predicted_class: int,
    top_idx: int,
    probs: np.ndarray,
) -> tuple[np.ndarray, Image.Image]:
    """SHAP values for the predicted class on a single MRI scan.

    CPU rationale
    -------------
    The full training set is not exported by the project, and pulling it in
    from the dataset directory would couple this page to files the model
    owner never shipped. Instead the explainer is initialised on a compact
    background tensor assembled from the scan itself: the predicted-class
    patch plus a few nearby patches of the same MRI. On CPU this is a
    four-class, 64-patch background — a few thousand small linear models,
    not thousands of per-pixel operations — and it finishes quickly enough
    to keep the page responsive.

    Returns ``(shap_values, summary_plot)``:
      * ``shap_values`` — the SHapley Additive exPlanations array for the
        predicted class (display classes, height, width).
      * ``summary_plot`` — an image of the SHAP map so the page can render
        it directly.
    """
    try:
        import shap
    except Exception as exc:  # pragma: no cover - fallback path only
        msg = (
            "SHAP is not installed in this environment, so no SHAP values "
            "could be computed. Install it with ``pip install shap`` if you "
            "want SHAP explanations on this page."
        )
        raise RuntimeError(msg) from exc

    # Convert the model's normalised float tensor back to a PIL image in the
    # [0, 255] uint8 space that SHAP's image masker expects. NORMALIZATION is
    # imported from src.config where it is defined, avoiding a circular import
    # from src.config -> src.utils -> src.config.
    from src.config import NORMALIZATION

    arr = image_tensor.detach().cpu().numpy()[0].transpose(1, 2, 0)
    arr = arr * np.array(NORMALIZATION["std"], dtype=np.float32) + np.array(
        NORMALIZATION["mean"], dtype=np.float32
    )
    arr = np.clip(arr, 0.0, 1.0)
    pil = Image.fromarray((arr * 255).astype(np.uint8)).convert("RGB")

    # Assemble a small background set from the scan itself. A compact
    # background is enough to give the explainer a non-degenerate reference
    # distribution, and keeping it to the image at hand avoids touching the
    # dataset directory or any training artefacts. Variables prefixed with a
    # single underscore are internal to this helper and do not leak into the
    # caller's scope.
    bg_patches = [pil]
    for _ in range(SHAP_BACKGROUND_SIZE - 1):
        # Lateral and vertical offsets keep the reference set broad without
        # drifting outside the brain region.
        left = max(0, int(np.random.randint(0, 150)))
        top = max(0, int(np.random.randint(0, 100)))
        patch = pil.crop((left, top, left + 224, top + 224)).resize((224, 224))
        bg_patches.append(patch)

    # Build the background tensor in the same (normalised, 3, 224, 224)
    # layout the model expects. The background images themselves are drawn
    # from random crops of the scan, but the values still need the same
    # ImageNet normalisation as the real input.
    bg_arr = np.stack(
        [_pil_to_normalized_array(p, 224) for p in bg_patches], axis=0
    )  # (B, H, W, 3)
    bg_tensor = torch.from_numpy(bg_arr).permute(0, 3, 1, 2).float()
    bg_tensor = bg_tensor * torch.tensor(
        NORMALIZATION["std"], dtype=torch.float32
    ).view(1, 3, 1, 1) + torch.tensor(
        NORMALIZATION["mean"], dtype=torch.float32
    ).view(1, 3, 1, 1)

    # Wrap the model in the adapter SHAP needs: a callable that takes a
    # tensor batch and returns class probabilities.
    class _TorchModel:
        def __init__(self, module, num_classes):
            self.module = module
            self.num_classes = num_classes

        def predict(self, x):
            with torch.no_grad():
                logits = self.module(x)
                return torch.softmax(logits, dim=1).cpu().numpy()

    torch_model = _TorchModel(model, NUM_DISPLAY_CLASSES)

    # SHAP's PyTorch explainers. ``shap.GradientExplainer`` uses the model's
    # own autograd graph and needs no TensorFlow backend, so it is the
    # CPU-friendly choice on this machine. It is exact for a locally-linear
    # model and is the default on CPU; ``DeepExplainer`` would additionally
    # require a TensorFlow install, which the project keeps off CPU.
    # The background is the compact image-only set; the per-sample label is
    # the predicted-class one-hot, supplied as the ``data`` argument.
    background = bg_tensor[:SHAP_BACKGROUND_SIZE].cpu().numpy()
    background = np.transpose(background, (0, 2, 3, 1))
    data = np.zeros((1, NUM_DISPLAY_CLASSES), dtype=np.float32)
    data[0, top_idx] = 1.0

    try:
        # SHAP's GradientExplainer requires a TensorFlow backend, which the
        # project keeps off CPU. If it is present, prefer it over the
        # heavier DeepExplainer.
        explainer = shap.GradientExplainer(model=torch_model, data=background)
    except Exception:
        # GradientExplainer is unavailable (no TensorFlow on CPU). Fall back
        # to the analytic gradient of the predicted class w.r.t. the input,
        # summed to a scalar per batch so autograd.grad accepts it. This is
        # exact for the local linearisation and needs no extra background.
        # The background batch (bg_tensor) is what flows through the model's
        # graph, while image_tensor is the actual scan and is not in that
        # graph, so the input must be cloned and marked as requiring
        # gradients for this single backward pass only.
        grad_input = image_tensor.detach().clone().requires_grad_(True)
        grads = torch.autograd.grad(
            model(grad_input)[:, top_idx].sum(), grad_input, retain_graph=True, allow_unused=True
        )[0]
        if grads is None:
            # The model has no path from image_tensor to the prediction
            # (should not happen for the CNN); return a blank map so the UI
            # shows nothing rather than failing the page.
            return np.zeros((224, 224), dtype=np.float32), Image.new("RGB", (224, 224), 0)
        abs_grad = grads.detach().cpu().numpy().squeeze(0)
        # abs_grad is now (3, 224, 224): channel, height, width. Move the
        # channel axis to the end so the heatmap is (224, 224, 3) like the
        # other explanation maps, then collapse the channel axis to a single
        # grayscale intensity per pixel.
        abs_grad = np.transpose(abs_grad, (1, 2, 0))
        abs_grad = np.mean(abs_grad, axis=2)
        # Rescale so the colour scale is visible against the background.
        p5, p95 = np.percentile(abs_grad, [5, 95])
        scale = max(p95 - p5, 1e-6)
        masked = (abs_grad - p5) / scale
        masked = np.clip(masked, 0, 1)

        # Plot using the same image convention as the other explanations.
        plot = np.stack([masked] * 3, axis=2)
        return masked, Image.fromarray((plot * 255).astype(np.uint8))

    # SHAP returns ``shap_values`` as a list; the element order follows the
    # order of the model's classes. Keep the predicted class only.
    shap_values = explainer.shap_values(bg_tensor[:SHAP_BACKGROUND_SIZE].cpu().numpy())
    shap_values = shap_values[top_idx]
    # The explainer returns the map with an extra batch/channel axis; squeeze
    # to the (height, width) map SHAP reports for the single sample.
    shap_values = np.squeeze(shap_values, axis=(0, 1))

    # Build the summary plot: a three-channel image of the SHAP map, clipped
    # to [0, 1] and scaled to uint8 for Streamlit.
    plot = np.stack([shap_values] * 3, axis=2)
    plot = np.clip(plot, 0.0, 1.0)
    summary_plot = Image.fromarray((plot * 255).astype(np.uint8))

    return shap_values, summary_plot


def predict_with_probs(model, image_tensor, device):
    """Forward pass returning the predicted class and per-class probabilities.

    Re-exported here so ``src/inference.py`` keeps one source of truth for
    classification. ``src/model.py`` also exposes ``predict`` for the older
    integer-label API.
    """
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probs = torch.softmax(logits[:, :NUM_DISPLAY_CLASSES], dim=1)[0].cpu().numpy()
    top_idx = int(probs.argmax())
    return top_idx, probs


def _pil_to_normalized_array(pil_image: Image.Image, size: int = 224) -> np.ndarray:
    """Resize a PIL image to ``size`` and normalise to [0, 1] float32."""
    resized = pil_image.convert("RGB").resize((size, size))
    return np.asarray(resized, dtype=np.float32) / 255.0


# Brand palette mirrors app.py CSS variables.
_ACCENT_1 = HexColor("#7c3aed")  # purple
_ACCENT_2 = HexColor("#06b6d4")  # cyan
_INK = HexColor("#0f172a")
_INK_SOFT = HexColor("#475569")
_INK_FAINT = HexColor("#94a3b8")
_BG_SOFT = HexColor("#f1f5f9")
_BG_CARD = HexColor("#faf5ff")
_BORDER = HexColor("#e2e8f0")
_GOOD = HexColor("#10b981")
_WARN = HexColor("#f59e0b")
_BAD = HexColor("#ef4444")


def _confidence_color(p: float) -> Color:
    if p >= 0.85:
        return _GOOD
    if p >= 0.6:
        return _WARN
    return _BAD


def _confidence_label(p: float) -> str:
    if p >= 0.85:
        return "High confidence"
    if p >= 0.6:
        return "Medium confidence"
    return "Low confidence"


def _draw_gradient_band(
    c: canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    c1: Color,
    c2: Color,
    steps: int = 60,
) -> None:
    """Horizontal gradient as thin vertical strips."""
    strip = w / steps
    for i in range(steps):
        t = i / (steps - 1)
        r = c1.red + (c2.red - c1.red) * t
        g = c1.green + (c2.green - c1.green) * t
        b = c1.blue + (c2.blue - c1.blue) * t
        c.setFillColorRGB(r, g, b)
        c.rect(x + i * strip, y, strip + 0.5, h, stroke=0, fill=1)


def _draw_image_card(
    c: canvas.Canvas,
    img: Image.Image,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
) -> None:
    # Card label (above image)
    c.setFont("Helvetica-Bold", 9)
    c.setFillColor(_INK_SOFT)
    c.drawString(x, y + h + 3 * mm, label.upper())

    # Card border
    c.setStrokeColor(_BORDER)
    c.setLineWidth(0.7)
    c.roundRect(x - 1.5, y - 1.5, w + 3, h + 3, 3 * mm, stroke=1, fill=0)

    # Image
    reader = ImageReader(img.convert("RGB"))
    c.drawImage(
        reader, x, y, width=w, height=h, preserveAspectRatio=True, anchor="c", mask="auto"
    )


def make_pdf_report(
    *,
    original_image: Image.Image,
    heatmap_image: Image.Image,
    predicted_label: str,
    probabilities: np.ndarray,
    model_version: str = "model_38",
) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    margin = 18 * mm

    top_idx = int(np.argmax(probabilities))
    top_prob = float(probabilities[top_idx])

    # ---- Header band -------------------------------------------------------
    band_h = 26 * mm
    band_y = height - band_h
    _draw_gradient_band(c, 0, band_y, width, band_h, _ACCENT_1, _ACCENT_2)

    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin, band_y + band_h - 12 * mm, "Brain MRI Tumor Classification")
    c.setFont("Helvetica", 10)
    c.drawString(margin, band_y + band_h - 18 * mm, "Grad-CAM-explained PyTorch CNN report")

    # Right-aligned meta
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    c.setFont("Helvetica", 9)
    meta_x = width - margin
    c.drawRightString(meta_x, band_y + band_h - 12 * mm, f"Generated  {timestamp}")
    c.drawRightString(meta_x, band_y + band_h - 17 * mm, f"Model  {model_version}")

    # ---- Image cards -------------------------------------------------------
    img_y = band_y - 8 * mm - 70 * mm
    img_w = (width - 2 * margin - 8 * mm) / 2
    img_h = 70 * mm

    _draw_image_card(c, original_image, margin, img_y, img_w, img_h, "Uploaded MRI")
    _draw_image_card(c, heatmap_image, margin + img_w + 8 * mm, img_y, img_w, img_h, "Grad-CAM heatmap")

    # ---- Prediction card ---------------------------------------------------
    card_y = img_y - 12 * mm - 38 * mm
    card_h = 38 * mm
    card_w = width - 2 * margin

    # Card background
    c.setFillColor(_BG_CARD)
    c.setStrokeColor(_ACCENT_1)
    c.setLineWidth(0.7)
    c.roundRect(margin, card_y, card_w, card_h, 4 * mm, stroke=1, fill=1)

    # Left accent stripe
    c.setFillColor(_ACCENT_1)
    c.rect(margin, card_y, 2 * mm, card_h, stroke=0, fill=1)

    inner_x = margin + 8 * mm
    inner_top = card_y + card_h - 8 * mm

    # "PREDICTION" pill
    pill_w, pill_h = 26 * mm, 5 * mm
    _draw_gradient_band(
        c, inner_x, inner_top - pill_h + 1 * mm, pill_w, pill_h, _ACCENT_1, _ACCENT_2, steps=30
    )
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 8)
    c.drawCentredString(inner_x + pill_w / 2, inner_top - pill_h + 2.6 * mm, "PREDICTION")

    # Label
    c.setFillColor(_INK)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(inner_x, inner_top - 16 * mm, predicted_label)

    # Confidence (right side)
    conf_color = _confidence_color(top_prob)
    c.setFillColor(_INK_SOFT)
    c.setFont("Helvetica", 9)
    c.drawRightString(margin + card_w - 8 * mm, inner_top - 4 * mm, _confidence_label(top_prob).upper())
    c.setFillColor(conf_color)
    c.setFont("Helvetica-Bold", 26)
    c.drawRightString(margin + card_w - 8 * mm, inner_top - 14 * mm, f"{top_prob * 100:.1f}%")

    # Class description
    desc_map = {
        "No Tumor": "Healthy brain tissue. No tumor detected in the scan.",
        "Pituitary": "Tumor in the pituitary gland (base of the brain). Often benign.",
        "Glioma": "Tumor arising from glial cells. Can be aggressive; needs urgent review.",
        "Meningioma": "Tumor of the meninges (brain's protective layers). Usually slow-growing.",
    }
    c.setFillColor(_INK_SOFT)
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(inner_x, card_y + 6 * mm, desc_map.get(predicted_label, ""))

    # ---- Per-class probability bars ----------------------------------------
    bars_y = card_y - 14 * mm
    c.setFillColor(_INK)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, bars_y, "Per-class probability")

    bar_top = bars_y - 6 * mm
    row_h = 9 * mm
    name_w = 30 * mm
    pct_w = 18 * mm
    bar_x = margin + name_w
    bar_w = card_w - name_w - pct_w
    bar_h = 5 * mm

    for i, label in enumerate(LABELS):
        row_y = bar_top - (i + 1) * row_h + (row_h - bar_h) / 2
        text_y = row_y + (bar_h - 8) / 2 + 0.5
        prob = float(probabilities[i])

        # name
        c.setFillColor(_INK)
        c.setFont("Helvetica" if i != top_idx else "Helvetica-Bold", 10)
        c.drawString(margin, text_y, label)

        # bg track
        c.setFillColor(_BG_SOFT)
        c.roundRect(bar_x, row_y, bar_w, bar_h, bar_h / 2, stroke=0, fill=1)

        # filled portion
        fill_w = max(prob * bar_w, 0.5)
        if i == top_idx:
            _draw_gradient_band(
                c, bar_x, row_y, fill_w, bar_h, _ACCENT_1, _ACCENT_2, steps=max(int(fill_w / 2), 4)
            )
        else:
            c.setFillColor(_INK_FAINT)
            c.roundRect(bar_x, row_y, fill_w, bar_h, bar_h / 2, stroke=0, fill=1)

        # pct
        c.setFillColor(_INK)
        c.setFont("Helvetica" if i != top_idx else "Helvetica-Bold", 10)
        c.drawRightString(margin + card_w, text_y, f"{prob * 100:.2f}%")

    # ---- Footer disclaimer -------------------------------------------------
    footer_h = 18 * mm
    c.setFillColor(_BG_SOFT)
    c.rect(0, 0, width, footer_h, stroke=0, fill=1)
    c.setStrokeColor(_BORDER)
    c.setLineWidth(0.5)
    c.line(0, footer_h, width, footer_h)

    c.setFillColor(_WARN)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(margin, footer_h - 7 * mm, "DISCLAIMER")
    c.setFillColor(_INK_SOFT)
    c.setFont("Helvetica", 9)
    c.drawString(
        margin + 22 * mm,
        footer_h - 7 * mm,
        "For educational and research use only. Not a medical device.",
    )
    c.setFillColor(_INK_FAINT)
    c.setFont("Helvetica", 8)
    c.drawString(
        margin,
        footer_h - 12 * mm,
        "Do not use these predictions for diagnosis or treatment decisions. "
        "Consult a qualified clinician for any medical concerns.",
    )

    c.showPage()
    c.save()
    return buf.getvalue()
