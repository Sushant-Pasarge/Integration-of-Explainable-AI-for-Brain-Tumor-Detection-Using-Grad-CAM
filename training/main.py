"""Entry point for the standalone training pipeline.

Example (from the repository root):
    python -m training.main custom_cnn
    python -m training.main vgg16 --lr 1e-4 --epochs 20
    python -m training.main alexnet --batch-size 64

The Testing folder is never used here. It is only consumed by
training/evaluate.py, which is run separately on the selected checkpoint.
"""

from __future__ import annotations

from training.train import main

if __name__ == "__main__":
    main()
