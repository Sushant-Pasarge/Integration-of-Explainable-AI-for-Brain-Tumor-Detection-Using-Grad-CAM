"""Training loop, validation, checkpointing, and CLI for all project models."""

from __future__ import annotations

import argparse
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from training.artifacts import (
    plot_training_history,
    write_epoch_csv,
    write_json,
    write_status,
)
from training.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    PATIENCE,
    RESULTS_DIR,
    SEED,
    TRAINING_DIR,
    TRAINING_CHECKPOINTS,
    USE_AMP,
    WEIGHT_DECAY,
    model_results_dir,
)
from training.dataset import load_split
from training.models import TransferModel, count_parameters, resolve_model

LOSS_FN = nn.CrossEntropyLoss()
TRANSFER_MODELS = {"vgg16", "alexnet"}


def _cache_features(
    model: TransferModel,
    loader: DataLoader,
    *,
    split_name: str,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> TensorDataset:
    """Run a frozen backbone once so CPU training only updates the small head."""
    model.eval()
    feature_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    total_batches = len(loader)
    report_interval = max(1, total_batches // 20)

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader, start=1):
            features = model.extract_features(images.to(DEVICE)).cpu()
            feature_batches.append(features)
            label_batches.append(labels.cpu())
            if (
                batch_index % report_interval == 0
                or batch_index == total_batches
            ):
                print(
                    f"Extracting {split_name} features: "
                    f"{batch_index}/{total_batches} batches."
                )
                if progress_callback is not None:
                    progress_callback(split_name, batch_index, total_batches)

    if not feature_batches:
        raise ValueError("The training or validation split contains no images.")
    return TensorDataset(torch.cat(feature_batches), torch.cat(label_batches))


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer | None,
    *,
    cached_features: bool,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad if is_training else torch.inference_mode
    with context():
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            if is_training:
                optimizer.zero_grad(set_to_none=True)

            outputs = (
                model.classifier(inputs)
                if cached_features
                else model(inputs)
            )
            loss = LOSS_FN(outputs, targets)

            if is_training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * targets.size(0)
            correct += int((outputs.argmax(dim=1) == targets).sum().item())
            total += targets.size(0)

    if total == 0:
        raise ValueError("Cannot run an epoch with an empty data loader.")
    return {"loss": running_loss / total, "accuracy": correct / total}


def _save_best_checkpoint(
    model: nn.Module,
    *,
    model_name: str,
    pretrained: bool,
    pretrained_warning: str | None,
    checkpoint_path: Path,
    epoch: int,
    val_loss: float,
    val_accuracy: float,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(
        {
            "model_name": model_name,
            "class_names": CLASS_NAMES,
            "pretrained": pretrained,
            "training_mode": (
                "imagenet_pretrained" if pretrained else "trained_from_scratch"
            ),
            "pretrained_warning": pretrained_warning,
            "epoch": epoch,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "model_state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
        },
        temporary_path,
    )
    temporary_path.replace(checkpoint_path)


def train(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    checkpoint_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    use_amp: bool = USE_AMP,
    pretrained: bool | None = None,
) -> dict[str, Any]:
    """Train a model and persist best weights plus real per-epoch history."""
    if model_name not in {"custom_cnn", *TRANSFER_MODELS}:
        raise ValueError(f"Unknown model: {model_name}")
    if epochs < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("epochs, patience, and learning_rate must be positive.")

    checkpoint_path = Path(checkpoint_path or TRAINING_CHECKPOINTS[model_name])
    results_dir = Path(results_dir or (
        model_results_dir(model_name)
        if model_name in TRANSFER_MODELS
        else RESULTS_DIR / model_name
    ))
    history_path = results_dir / "training_history.json"
    epochs_path = results_dir / "epochs.csv"
    curves_path = results_dir / "training_curves.png"
    requested_pretrained = (
        model_name in TRANSFER_MODELS and pretrained is not False
    )
    status_details = {
        "checkpoint": str(checkpoint_path),
        "max_epochs": epochs,
        "epochs_completed": 0,
        "pretrained": requested_pretrained,
        "training_mode": (
            "imagenet_pretrained"
            if requested_pretrained
            else "trained_from_scratch"
        ),
    }
    initial_status = (
        "loading_pretrained_weights"
        if requested_pretrained
        else "training"
    )
    write_status(results_dir, model_name, initial_status, **status_details)

    try:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        if DEVICE == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))

        model = resolve_model(
            model_name,
            num_classes=len(CLASS_NAMES),
            pretrained=model_name in TRANSFER_MODELS and requested_pretrained,
        ).to(DEVICE)
        actual_pretrained = bool(
            getattr(model, "pretrained", model_name in TRANSFER_MODELS)
        )
        pretrained_warning = getattr(model, "pretrained_warning", None)
        training_mode = (
            "imagenet_pretrained" if actual_pretrained else "trained_from_scratch"
        )
        status_details.update(
            pretrained=actual_pretrained,
            training_mode=training_mode,
        )
        if pretrained_warning:
            status_details["pretrained_warning"] = pretrained_warning
            status_details["message"] = pretrained_warning
            print(f"Warning: {pretrained_warning}")
        cached_features = (
            isinstance(model, TransferModel) and model.backbone_frozen
        )

        if cached_features:
            write_status(
                results_dir,
                model_name,
                "extracting_features",
                **status_details,
            )

            def report_feature_progress(
                split_name: str,
                completed_batches: int,
                total_batches: int,
            ) -> None:
                write_status(
                    results_dir,
                    model_name,
                    "extracting_features",
                    **status_details,
                    current_split=split_name,
                    feature_batches_completed=completed_batches,
                    feature_batches_total=total_batches,
                )

            train_data = _cache_features(
                model,
                train_loader,
                split_name="training",
                progress_callback=report_feature_progress,
            )
            val_data = _cache_features(
                model,
                val_loader,
                split_name="validation",
                progress_callback=report_feature_progress,
            )
            train_data_loader = DataLoader(
                train_data, batch_size=256, shuffle=True, num_workers=0
            )
            val_data_loader = DataLoader(
                val_data, batch_size=256, shuffle=False, num_workers=0
            )
        else:
            train_data_loader = train_loader
            val_data_loader = val_loader

        write_status(results_dir, model_name, "training", **status_details)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError(f"{model_name} has no trainable parameters.")
        optimizer = optim.Adam(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        scaler = (
            torch.amp.GradScaler(device="cuda")
            if use_amp and DEVICE == "cuda"
            else None
        )

        history: dict[str, Any] = {
            "model": model_name,
            "class_names": CLASS_NAMES,
            "pretrained": actual_pretrained,
            "training_mode": training_mode,
            "pretrained_warning": pretrained_warning,
            "backbone_frozen": cached_features,
            "trainable_parameters": count_parameters(model),
            "epochs_requested": epochs,
            "epochs_run": 0,
            "best_epoch": None,
            "best_val_loss": None,
            "best_val_accuracy": None,
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }
        best_loss = float("inf")
        wait_epochs = 0
        write_json(history_path, history)
        write_epoch_csv(history, epochs_path)

        for epoch in range(1, epochs + 1):
            train_metrics = _run_epoch(
                model,
                train_data_loader,
                optimizer,
                cached_features=cached_features,
                scaler=scaler,
            )
            val_metrics = _run_epoch(
                model,
                val_data_loader,
                None,
                cached_features=cached_features,
            )
            history["epochs_run"] = epoch
            history["train_loss"].append(train_metrics["loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_accuracy"].append(val_metrics["accuracy"])

            improved = val_metrics["loss"] < best_loss - 1e-4
            if improved:
                best_loss = val_metrics["loss"]
                wait_epochs = 0
                history["best_epoch"] = epoch
                history["best_val_loss"] = best_loss
                history["best_val_accuracy"] = val_metrics["accuracy"]
                _save_best_checkpoint(
                    model,
                    model_name=model_name,
                    pretrained=actual_pretrained,
                    pretrained_warning=pretrained_warning,
                    checkpoint_path=checkpoint_path,
                    epoch=epoch,
                    val_loss=best_loss,
                    val_accuracy=val_metrics["accuracy"],
                )
            else:
                wait_epochs += 1

            write_json(history_path, history)
            write_epoch_csv(history, epochs_path)
            plot_training_history(history, curves_path)
            status_details.update(
                epochs_completed=epoch,
                best_epoch=history["best_epoch"],
                best_val_loss=history["best_val_loss"],
                best_val_accuracy=history["best_val_accuracy"],
            )
            write_status(results_dir, model_name, "training", **status_details)
            print(
                f"{model_name} epoch {epoch}/{epochs} | "
                f"train loss {train_metrics['loss']:.4f} "
                f"acc {train_metrics['accuracy']:.4f} | "
                f"validation loss {val_metrics['loss']:.4f} "
                f"acc {val_metrics['accuracy']:.4f}"
            )

            if wait_epochs >= patience:
                print(f"Early stopping after {epoch} epochs.")
                break

        history["training_complete"] = True
        write_json(history_path, history)
        write_epoch_csv(history, epochs_path)
        write_status(
            results_dir,
            model_name,
            "evaluation_pending",
            **status_details,
        )
        print(
            f"Best validation accuracy: {history['best_val_accuracy'] * 100:.2f}% "
            f"(epoch {history['best_epoch']})"
        )
        print(f"Checkpoint: {checkpoint_path}")
        return history
    except Exception as exc:
        write_status(
            results_dir,
            model_name,
            "failed",
            **status_details,
            error=str(exc),
        )
        raise


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Brain MRI classifier."
    )
    parser.add_argument(
        "model_name",
        choices=["custom_cnn", "vgg16", "alexnet"],
        help="Architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", "--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train VGG16 from scratch instead of using ImageNet weights.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.no_pretrained and args.model_name != "vgg16":
        parser.error("--no-pretrained is only supported for VGG16.")

    results_dir = (
        model_results_dir(args.model_name)
        if args.model_name in TRANSFER_MODELS
        else RESULTS_DIR / args.model_name
    )
    checkpoint_path = args.checkpoint or TRAINING_CHECKPOINTS[args.model_name]
    write_status(
        results_dir,
        args.model_name,
        "preparing_data",
        checkpoint=str(checkpoint_path),
        max_epochs=args.epochs,
        epochs_completed=0,
    )
    try:
        train_loader, val_loader, _ = load_split(
            TRAINING_DIR,
            batch_size=args.batch_size,
        )
    except Exception as exc:
        write_status(
            results_dir,
            args.model_name,
            "failed",
            checkpoint=str(checkpoint_path),
            error=str(exc),
        )
        raise
    if val_loader is None:
        raise RuntimeError("Training data setup did not produce a validation split.")

    history = train(
        args.model_name,
        train_loader,
        val_loader,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        checkpoint_path=checkpoint_path,
        results_dir=results_dir,
        use_amp=USE_AMP and not args.no_amp,
        pretrained=False if args.no_pretrained else None,
    )

    from training.evaluate import evaluate

    try:
        evaluate(
            args.model_name,
            checkpoint_path=checkpoint_path,
            results_dir=results_dir,
            plots_dir=results_dir,
            eval_dir=results_dir,
        )
    except Exception as exc:
        write_status(
            results_dir,
            args.model_name,
            "evaluation_failed",
            checkpoint=str(checkpoint_path),
            epochs_completed=history["epochs_run"],
            error=str(exc),
        )
        raise

    print(f"Training and held-out evaluation completed for {args.model_name}.")
    return history


if __name__ == "__main__":
    main()
