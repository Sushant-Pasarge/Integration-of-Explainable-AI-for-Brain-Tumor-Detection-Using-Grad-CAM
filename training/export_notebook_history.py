"""Export the captured Custom CNN notebook epoch logs without retraining."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from training.artifacts import plot_training_history, write_epoch_csv
from training.config import PROJECT_ROOT, RESULTS_DIR

_EPOCH_PATTERN = re.compile(
    r"Epoch (?P<epoch>\d+),.*?"
    r"Train Loss: (?P<train_loss>\d+(?:\.\d+)?), "
    r"Train Accuracy: (?P<train_accuracy>\d+(?:\.\d+)?)%\s*"
    r"Eval Loss: (?P<val_loss>\d+(?:\.\d+)?), "
    r"Eval Accuracy: (?P<val_accuracy>\d+(?:\.\d+)?)%",
    re.DOTALL,
)
_NOTEBOOK_PATH = (
    PROJECT_ROOT
    / "notebooks"
    / "brain-tumor-classification-pytorch-99-3-test.ipynb"
)


def _extract_history(notebook_path: Path) -> dict[str, Any]:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    rows: list[re.Match[str]] = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", []))
            matches = list(_EPOCH_PATTERN.finditer(text))
            if len(matches) > len(rows):
                rows = matches

    if not rows:
        raise ValueError(
            f"No captured per-epoch training metrics were found in {notebook_path}."
        )
    epoch_numbers = [int(row["epoch"]) for row in rows]
    if epoch_numbers != list(range(len(rows))):
        raise ValueError(
            f"Captured notebook epochs are not a complete zero-based sequence: "
            f"{epoch_numbers}."
        )

    return {
        "train_loss": [float(row["train_loss"]) for row in rows],
        "val_loss": [float(row["val_loss"]) for row in rows],
        "train_accuracy": [float(row["train_accuracy"]) / 100 for row in rows],
        "val_accuracy": [float(row["val_accuracy"]) / 100 for row in rows],
    }


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description="Export actual Custom CNN epoch metrics captured in the notebook."
    )
    parser.add_argument("--notebook", type=Path, default=_NOTEBOOK_PATH)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR / "custom_cnn",
    )
    args = parser.parse_args(argv)

    history = _extract_history(args.notebook)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "epochs.csv"
    write_epoch_csv(history, csv_path)
    plot_training_history(history, args.results_dir / "training_curves.png")
    print(
        f"Exported {len(history['train_loss'])} recorded epochs from "
        f"{args.notebook} to {csv_path}."
    )
    return csv_path


if __name__ == "__main__":
    main()
