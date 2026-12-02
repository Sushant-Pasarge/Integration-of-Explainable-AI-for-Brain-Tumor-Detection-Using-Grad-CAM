"""Evaluate a completed checkpoint on the untouched Testing partition."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from training.artifacts import write_json, write_status
from training.config import (
    CLASS_NAMES,
    CLASS_DISPLAY_NAMES,
    DEVICE,
    LEGACY_CUSTOM_OUTPUT_CLASS_NAMES,
    RESULTS_DIR,
    TESTING_DIR,
    TRAINING_CHECKPOINTS,
    model_results_dir,
)
from training.dataset import _build_transform, _parallel_loader
from training.models import resolve_model


def _load_checkpoint(
    path: Path, model_name: str
) -> tuple[torch.nn.Module, list[int], int, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    training_metadata: dict[str, Any] = {}
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        if checkpoint.get("model_name", model_name) != model_name:
            raise ValueError(f"Checkpoint at {path} is not a {model_name} model.")
        if checkpoint.get("class_names", CLASS_NAMES) != CLASS_NAMES:
            raise ValueError(
                f"Checkpoint class order does not match {CLASS_NAMES}: "
                f"{checkpoint.get('class_names')}."
            )
        state_dict = checkpoint["model_state_dict"]
        checkpoint_class_names = checkpoint.get("class_names", CLASS_NAMES)
        training_metadata = {
            key: checkpoint[key]
            for key in ("pretrained", "training_mode", "pretrained_warning")
            if key in checkpoint
        }
    else:
        state_dict = checkpoint

        # model_38 was trained with a five-neuron head, but its notebook used
        # only four labels. The saved confusion-matrix axis order records the
        # first four output-to-class mappings.
        checkpoint_class_names = CLASS_NAMES
        if model_name == "custom_cnn":
            output_weight = state_dict.get("fc2.weight")
            if not isinstance(output_weight, torch.Tensor) or output_weight.ndim != 2:
                raise ValueError(
                    f"Custom CNN checkpoint at {path} has no valid fc2.weight."
                )
            output_count = int(output_weight.shape[0])
            if output_count == len(LEGACY_CUSTOM_OUTPUT_CLASS_NAMES) + 1:
                checkpoint_class_names = LEGACY_CUSTOM_OUTPUT_CLASS_NAMES
            elif output_count != len(CLASS_NAMES):
                raise ValueError(
                    f"Custom CNN checkpoint at {path} has {output_count} outputs; "
                    f"expected {len(CLASS_NAMES)} or "
                    f"{len(LEGACY_CUSTOM_OUTPUT_CLASS_NAMES) + 1}."
                )

    if model_name == "custom_cnn":
        output_weight = state_dict.get("fc2.weight")
        if not isinstance(output_weight, torch.Tensor) or output_weight.ndim != 2:
            raise ValueError(f"Custom CNN checkpoint at {path} has no valid fc2.weight.")
        output_count = int(output_weight.shape[0])
    else:
        output_count = len(CLASS_NAMES)

    if (
        len(checkpoint_class_names) != len(CLASS_NAMES)
        or set(checkpoint_class_names) != set(CLASS_NAMES)
    ):
        raise ValueError(
            f"Checkpoint at {path} maps outputs to unexpected classes: "
            f"{checkpoint_class_names}."
        )

    model = resolve_model(
        model_name,
        num_classes=output_count,
        pretrained=False,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    class_column_indices = [
        checkpoint_class_names.index(class_name) for class_name in CLASS_NAMES
    ]
    return model, class_column_indices, output_count, training_metadata


def _collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    class_column_indices: list[int],
    output_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_targets: list[int] = []
    all_predictions: list[int] = []
    all_probabilities: list[np.ndarray] = []

    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs.to(DEVICE))
            if logits.ndim != 2 or logits.shape[1] != output_count:
                raise ValueError(
                    f"Model returned logits with unexpected shape {tuple(logits.shape)}."
                )
            class_logits = logits[:, class_column_indices]
            probabilities = torch.softmax(class_logits, dim=1).cpu().numpy()
            all_targets.extend(targets.numpy().tolist())
            all_predictions.extend(class_logits.argmax(dim=1).cpu().numpy().tolist())
            all_probabilities.extend(probabilities)

    if not all_targets:
        raise ValueError("The Testing folder contains no images.")
    return (
        np.asarray(all_targets, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
        np.asarray(all_probabilities, dtype=np.float64),
    )


def _plot_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )
    display.plot(ax=axis, cmap="Blues", colorbar=True)
    axis.set_title("Confusion matrix — untouched Testing set")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_roc_curves(
    targets: np.ndarray,
    probabilities: np.ndarray,
    path: Path,
) -> dict[str, float | None]:
    figure, axis = plt.subplots(figsize=(7, 6))
    aucs: dict[str, float | None] = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        binary_targets = targets == class_index
        if binary_targets.all() or not binary_targets.any():
            aucs[class_name] = None
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(
            binary_targets,
            probabilities[:, class_index],
        )
        auc = float(roc_auc_score(binary_targets, probabilities[:, class_index]))
        aucs[class_name] = auc
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{CLASS_DISPLAY_NAMES[class_name]} (AUC = {auc:.3f})",
        )
    defined_aucs = [value for value in aucs.values() if value is not None]
    if len(defined_aucs) != len(CLASS_NAMES):
        plt.close(figure)
        raise ValueError("ROC-AUC requires at least one test image from every class.")
    macro_auc = float(np.mean(defined_aucs))
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"One-vs-rest ROC curves (macro AUC = {macro_auc:.3f})")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return aucs


def _plot_precision_recall_curves(
    targets: np.ndarray,
    probabilities: np.ndarray,
    path: Path,
) -> dict[str, float]:
    figure, axis = plt.subplots(figsize=(7, 6))
    average_precisions: dict[str, float] = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        binary_targets = targets == class_index
        if binary_targets.all() or not binary_targets.any():
            plt.close(figure)
            raise ValueError(
                f"Precision-recall evaluation requires positive and negative "
                f"test examples for {class_name}."
            )
        precision, recall, _ = precision_recall_curve(
            binary_targets,
            probabilities[:, class_index],
        )
        average_precision = float(
            average_precision_score(binary_targets, probabilities[:, class_index])
        )
        average_precisions[class_name] = average_precision
        axis.plot(
            recall,
            precision,
            label=(
                f"{CLASS_DISPLAY_NAMES[class_name]} "
                f"(AP = {average_precision:.3f})"
            ),
        )

    macro_average_precision = float(np.mean(list(average_precisions.values())))
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(
        "One-vs-rest precision-recall curves "
        f"(macro average precision = {macro_average_precision:.3f})"
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return average_precisions


def _write_prediction_csvs(
    dataset: ImageFolder,
    targets: np.ndarray,
    probabilities: np.ndarray,
    test_dir: Path,
    eval_dir: Path,
) -> tuple[Path, Path]:
    probabilities_path = eval_dir / "prediction_probabilities.csv"
    labels_path = eval_dir / "true_labels.csv"
    relative_paths = [
        Path(image_path).relative_to(test_dir).as_posix()
        for image_path, _ in dataset.samples
    ]
    with probabilities_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", *CLASS_NAMES])
        for image_path, row in zip(relative_paths, probabilities, strict=True):
            writer.writerow([image_path, *[float(value) for value in row]])
    with labels_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_label"])
        for image_path, target in zip(relative_paths, targets, strict=True):
            writer.writerow([image_path, CLASS_NAMES[int(target)]])
    return probabilities_path, labels_path


def evaluate(
    model_name: str,
    checkpoint_path: str | Path | None = None,
    *,
    test_dir: str | Path = TESTING_DIR,
    results_dir: str | Path | None = None,
    plots_dir: str | Path | None = None,
    eval_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Measure classification performance and save real metrics and plots."""
    if model_name not in {"custom_cnn", "vgg16", "alexnet"}:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint_path = Path(checkpoint_path or TRAINING_CHECKPOINTS[model_name])
    results_dir = Path(
        results_dir
        or (
            model_results_dir(model_name)
            if model_name in {"vgg16", "alexnet"}
            else RESULTS_DIR / model_name
        )
    )
    plots_dir = Path(plots_dir or results_dir)
    eval_dir = Path(eval_dir or results_dir)
    for directory in (results_dir, plots_dir, eval_dir):
        directory.mkdir(parents=True, exist_ok=True)

    write_status(
        results_dir,
        model_name,
        "evaluating",
        checkpoint=str(checkpoint_path),
    )
    test_dir = Path(test_dir).resolve()
    model, class_column_indices, output_count, training_metadata = _load_checkpoint(
        checkpoint_path,
        model_name,
    )
    write_status(
        results_dir,
        model_name,
        "evaluating",
        checkpoint=str(checkpoint_path),
        **training_metadata,
    )
    dataset = ImageFolder(
        root=test_dir,
        transform=_build_transform(augment=False),
    )
    if dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"Expected Testing classes {CLASS_NAMES}, found {dataset.classes}."
        )
    loader = _parallel_loader(dataset, train=False)
    targets, predictions, probabilities = _collect_predictions(
        model,
        loader,
        class_column_indices,
        output_count,
    )

    accuracy = float(np.mean(targets == predictions))
    matrix = confusion_matrix(
        targets,
        predictions,
        labels=range(len(CLASS_NAMES)),
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=range(len(CLASS_NAMES)),
        zero_division=0,
    )
    report = classification_report(
        targets,
        predictions,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    confusion_path = plots_dir / "confusion_matrix.png"
    roc_path = plots_dir / "roc_auc.png"
    precision_recall_path = plots_dir / "precision_recall.png"
    _plot_confusion_matrix(matrix, confusion_path)
    aucs = _plot_roc_curves(targets, probabilities, roc_path)
    average_precisions = _plot_precision_recall_curves(
        targets,
        probabilities,
        precision_recall_path,
    )
    probabilities_path, labels_path = _write_prediction_csvs(
        dataset,
        targets,
        probabilities,
        test_dir,
        eval_dir,
    )
    macro_auc = float(np.mean([value for value in aucs.values() if value is not None]))
    macro_average_precision = float(np.mean(list(average_precisions.values())))

    total = int(support.sum())
    results: dict[str, Any] = {
        "model": model_name,
        "status": "complete",
        "checkpoint": str(checkpoint_path),
        **training_metadata,
        "test_dir": str(Path(test_dir)),
        "eval_images": int(targets.size),
        "class_names": CLASS_NAMES,
        "accuracy": accuracy,
        "precision": {
            "macro": float(precision.mean()),
            "weighted": float(np.average(precision, weights=support)) if total else 0.0,
        },
        "recall": {
            "macro": float(recall.mean()),
            "weighted": float(np.average(recall, weights=support)) if total else 0.0,
        },
        "f1": {
            "macro": float(f1.mean()),
            "weighted": float(np.average(f1, weights=support)) if total else 0.0,
        },
        "per_class": [
            {
                "class": class_name,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, class_name in enumerate(CLASS_NAMES)
        ],
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "roc_auc_ovr": aucs,
        "roc_auc_ovr_macro": macro_auc,
        "average_precision": {
            "per_class": average_precisions,
            "macro": macro_average_precision,
        },
        "plots": {
            "confusion_matrix": str(confusion_path),
            "roc_auc": str(roc_path),
            "precision_recall": str(precision_recall_path),
            "prediction_probabilities": str(probabilities_path),
            "true_labels": str(labels_path),
        },
    }

    eval_path = eval_dir / "eval_metrics.json"
    write_json(eval_path, results)
    write_status(
        results_dir,
        model_name,
        "complete",
        checkpoint=str(checkpoint_path),
        eval_metrics=str(eval_path),
        eval_images=int(targets.size),
        accuracy=accuracy,
        macro_f1=float(f1.mean()),
        **training_metadata,
    )

    if verbose:
        print(f"\nEvaluation of {model_name} on {targets.size} held-out images")
        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(
            classification_report(
                targets,
                predictions,
                labels=range(len(CLASS_NAMES)),
                target_names=CLASS_NAMES,
                zero_division=0,
            )
        )
        print(f"Confusion matrix:\n{matrix}")
        print(f"Macro ROC-AUC: {macro_auc:.4f}")
        print(f"Macro average precision: {macro_average_precision:.4f}")
        print(f"Results: {eval_path}")
    return results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Evaluate a completed Brain MRI classifier checkpoint."
    )
    parser.add_argument(
        "model_name",
        choices=["custom_cnn", "vgg16", "alexnet"],
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--test-dir", type=Path, default=TESTING_DIR)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    results_dir = args.results_dir or (
        model_results_dir(args.model_name)
        if args.model_name in {"vgg16", "alexnet"}
        else RESULTS_DIR / args.model_name
    )
    try:
        return evaluate(
            args.model_name,
            checkpoint_path=args.checkpoint,
            test_dir=args.test_dir,
            results_dir=results_dir,
            plots_dir=results_dir,
            eval_dir=results_dir,
        )
    except Exception as exc:
        write_status(
            results_dir,
            args.model_name,
            "evaluation_failed",
            error=str(exc),
        )
        raise


if __name__ == "__main__":
    main()
