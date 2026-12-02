"""Model builders for the standalone pipeline.

Implements the three required architectures, all producing exactly four
outputs:

* Custom CNN  — trained from scratch.
* VGG16       — ImageNet pretrained by default, with a scratch-training fallback.
* AlexNet     — ImageNet pretrained backbone, classifier replaced for 4 classes.

All three are self-contained here so models/model.py, src/model.py and
app.py are never modified. ``feature_extractor`` returns the part of the
network that produces a 7x7 spatial feature map, which is what the Grad-CAM /
explainability code in src/utils.py expects.
"""

from __future__ import annotations

import socket
from pathlib import Path
from urllib.error import URLError

import torch
import torch.nn as nn
import torchvision.models as tv
from torch import Tensor

_WEIGHT_DOWNLOAD_ERRORS = (
    URLError,
    socket.gaierror,
    socket.timeout,
    TimeoutError,
    ConnectionError,
)
_VGG16_DOWNLOAD_FAILURE: str | None = None

# ---------------------------------------------------------------------------
# Custom CNN (trained from scratch)
# ---------------------------------------------------------------------------


class CustomCNN(nn.Module):
    """Same architecture as the project's MyModel but with a 4-way head so the
    pipeline never reads src/model.py."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=4, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=4, stride=1, padding=0)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=3)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(6 * 6 * 128, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool2(x)
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def train_custom_cnn(num_classes: int = 4) -> CustomCNN:
    return CustomCNN(num_classes=num_classes)


# ---------------------------------------------------------------------------
# Frozen ImageNet feature extractors with a compact trainable classifier.
# ---------------------------------------------------------------------------

class TransferModel(nn.Module):
    """Convolutional backbone with global pooling and a linear classifier."""

    def __init__(
        self,
        features: nn.Module,
        feature_channels: int,
        num_classes: int,
        *,
        pretrained: bool,
        pretrained_warning: str | None = None,
    ) -> None:
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(feature_channels, num_classes)
        self.pretrained = pretrained
        self.pretrained_warning = pretrained_warning
        self.backbone_frozen = pretrained
        if self.backbone_frozen:
            for parameter in self.features.parameters():
                parameter.requires_grad = False

    def extract_features(self, images: Tensor) -> Tensor:
        return self.pool(self.features(images)).flatten(1)

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.extract_features(images))


def build_vgg16(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Build VGG16, falling back to trainable scratch weights on download errors.

    TorchVision checks its local weights cache before attempting a download.
    A failed download is remembered for this process to avoid repeating the
    same DNS/network request on Streamlit reruns.
    """
    global _VGG16_DOWNLOAD_FAILURE

    weights = tv.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    warning = None
    cached_weights = (
        Path(torch.hub.get_dir())
        / "checkpoints"
        / Path(tv.VGG16_Weights.IMAGENET1K_V1.url).name
    )
    skip_retry = bool(
        pretrained
        and _VGG16_DOWNLOAD_FAILURE
        and not cached_weights.is_file()
    )
    if skip_retry:
        warning = _VGG16_DOWNLOAD_FAILURE
        weights = None
        pretrained = False
    else:
        try:
            backbone = tv.vgg16(weights=weights)
        except _WEIGHT_DOWNLOAD_ERRORS as exc:
            if not pretrained:
                raise
            _VGG16_DOWNLOAD_FAILURE = (
                "Could not download the pretrained VGG16 ImageNet weights because "
                f"the internet/DNS connection failed ({exc}). Check your connection "
                "and DNS settings. VGG16 will be trained from scratch, not pretrained."
            )
            warning = _VGG16_DOWNLOAD_FAILURE
            pretrained = False
            backbone = tv.vgg16(weights=None)
    if skip_retry:
        backbone = tv.vgg16(weights=None)

    features = backbone.features
    del backbone
    return TransferModel(
        features,
        feature_channels=512,
        num_classes=num_classes,
        pretrained=pretrained,
        pretrained_warning=warning,
    )


# ---------------------------------------------------------------------------
# AlexNet (ImageNet pretrained, classifier replaced for 4 classes)
# ---------------------------------------------------------------------------


def build_alexnet(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """AlexNet ImageNet features with a trainable four-class transfer head."""
    weights = tv.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = tv.alexnet(weights=weights)
    features = backbone.features
    del backbone
    return TransferModel(
        features,
        feature_channels=256,
        num_classes=num_classes,
        pretrained=pretrained,
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def feature_extractor(model: nn.Module) -> nn.Module | None:
    """Return the sub-module that produces a spatial feature map, for Grad-CAM.

    The Grad-CAM helper in src/utils.py assumes the target layer lives inside
    the convolutional body (bn4 for the custom CNN, features[-1] for VGG16/
    AlexNet). The pipeline keeps the same interface so the existing Grad-CAM
    code can be reused unchanged.
    """
    if isinstance(model, CustomCNN):
        return model.bn4
    if isinstance(model, TransferModel):
        return model.features[-1]
    return None


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_model(name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Instantiate one of the three architectures by name (requirement 6)."""
    registry = {
        "custom_cnn": lambda: train_custom_cnn(num_classes=num_classes),
        "vgg16": lambda: build_vgg16(num_classes=num_classes, pretrained=pretrained),
        "alexnet": lambda: build_alexnet(num_classes=num_classes, pretrained=pretrained),
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(registry)}.")
    return registry[name]()


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    val_accuracy: float,
    path: str | Path,
) -> None:
    """Persist weights + training state for exact resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        },
        path,
    )
