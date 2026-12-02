"""Persistence helpers for truthful training and evaluation status."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically so the dashboard never reads a partial result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def write_epoch_csv(history: dict[str, Any], path: str | Path) -> None:
    """Write recorded epoch metrics, with accuracy expressed as percentages."""
    metric_keys = (
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy",
    )
    metrics = [history[key] for key in metric_keys]
    lengths = {len(values) for values in metrics}
    if len(lengths) != 1:
        raise ValueError("Per-epoch metric arrays must have matching lengths.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "Epoch",
                "Training Loss",
                "Validation Loss",
                "Training Accuracy",
                "Validation Accuracy",
            ]
        )
        for epoch, values in enumerate(zip(*metrics, strict=True), start=1):
            train_loss, val_loss, train_accuracy, val_accuracy = values
            writer.writerow(
                [
                    epoch,
                    train_loss,
                    val_loss,
                    float(train_accuracy) * 100,
                    float(val_accuracy) * 100,
                ]
            )
    temporary_path.replace(path)


def write_status(
    results_dir: str | Path,
    model_name: str,
    status: str,
    **details: Any,
) -> None:
    payload = {
        "model": model_name,
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    write_json(Path(results_dir) / "status.json", payload)


def plot_training_history(history: dict[str, Any], out_path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, history["train_loss"], label="Training Loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(
        epochs,
        [float(value) * 100 for value in history["train_accuracy"]],
        label="Training Accuracy",
    )
    axes[1].plot(
        epochs,
        [float(value) * 100 for value in history["val_accuracy"]],
        label="Validation Accuracy",
    )
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
