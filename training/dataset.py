"""Dataset loading for the standalone training/evaluation pipeline.

Everything here is read-only with respect to the existing project: it only
consumes the user's Dataset/Training and Dataset/Testing folders. The folder
names and the class order come straight from config.py, and no training,
validation or model-selection decision ever touches the Testing folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from training.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    SEED,
    VAL_SPLIT,
)

# ImageNet normalisation, matching the pretrained backbones.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class MRIWarnDataset(Dataset):
    """Thin wrapper around ImageFolder that surfaces load errors as a clean
    exception instead of silently returning None."""

    def __init__(self, inner: Dataset):
        self._inner = inner

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, index):
        try:
            return self._inner[index]
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                f"Failed to load sample at index {index} "
                f"(path: {self._inner.samples[index][0]}): {exc}"
            ) from exc


def _parallel_loader(
    dataset: Dataset, train: bool, batch_size: int | None = None
) -> DataLoader:
    """Build a DataLoader with a reproducible, seed-aware worker."""
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=batch_size or BATCH_SIZE,
        shuffle=train,
        num_workers=0,  # 0 keeps the run deterministic on Windows without
                        # worrying about worker seeding on the user's machine.
        generator=generator,
        drop_last=False,
    )


def _build_transform(augment: bool) -> transforms.Compose:
    """Preprocessing tuned per architecture (requirement 7).

    Both the ImageNet backbones and the custom CNN consume 224x224 RGB with
    ImageNet mean/std normalisation, so the augmentation choice is the only
    difference between train and eval transforms.
    """
    if augment:
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def stratified_split(
    dataset: Dataset,
    *,
    val_split: float = VAL_SPLIT,
    seed: int = SEED,
) -> tuple[Subset, Subset]:
    """Deterministic, stratified train/val split of *dataset*.

    Returns:
        (train_subset, val_subset)

    The split is stratified: the same fraction of every class lands in the
    validation set, and the same random seed always reproduces the exact same
    indices. It never reads the Testing folder.

    *dataset* is expected to be the wrapped MRIWarnDataset (which does not
    expose :attr:`~torchvision.datasets.ImageFolder.samples`), so we reach
    through to the underlying ImageFolder to enumerate samples.
    """
    # The wrapped dataset does not expose .samples directly; find the inner
    # ImageFolder that was constructed from *root*.
    inner: ImageFolder | None = None
    for obj in dataset.__dict__.values():
        if isinstance(obj, ImageFolder):
            inner = obj
            break
    if inner is None:
        raise RuntimeError(
            "Could not locate the inner ImageFolder inside the wrapped dataset"
        )
    targets = np.array([int(s[1]) for s in inner.samples], dtype=np.int64)

    n = len(targets)
    n_val = int(round(n * val_split))
    if n_val < 1:
        return dataset, Subset(dataset, np.arange(0))  # nothing in val

    # Deterministic ordering: group indices by class, shuffle *within* each
    # class with the same seed, then round-robin assign to val so each class is
    # represented proportionally.
    rng = np.random.default_rng(seed)
    val_idx: list[int] = []
    train_idx: list[int] = []

    per_class: dict[int, list[int]] = {}
    for i, t in enumerate(targets):
        per_class.setdefault(int(t), []).append(i)

    for idxs in per_class.values():
        idxs = np.asarray(idxs)
        rng.shuffle(idxs)
        n_cls_val = max(1, int(round(len(idxs) * val_split))) if len(idxs) else 0
        # Clamp per-class validation count so the global total matches n_val.
        n_cls_val = min(n_cls_val, len(idxs))
        val_idx.extend(idxs[:n_cls_val].tolist())
        train_idx.extend(idxs[n_cls_val:].tolist())

    # Rebalance so the global validation count matches the requested split
    # exactly (round-robin redistribution between classes).
    val_set = set(val_idx)
    train_set = set(train_idx)
    if len(val_idx) != n_val:
        surplus = len(val_idx) - n_val
        # Remove surplus from the largest classes first.
        for _ in sorted(per_class, key=lambda c: -len(per_class[c])):
            if surplus <= 0:
                break
            for i in list(train_set):
                if i in val_set:
                    val_set.remove(i)
                    train_set.add(i)
                    surplus -= 1
                    break
    else:
        # Deficit: pull back from train into val from the largest classes.
        deficit = n_val - len(val_idx)
        for _ in sorted(per_class, key=lambda c: -len(per_class[c])):
            if deficit <= 0:
                break
            for i in list(train_set):
                train_set.remove(i)
                val_set.add(i)
                deficit -= 1
                break

    val_subset = Subset(dataset, sorted(val_set))
    train_subset = Subset(dataset, sorted(train_set))
    return train_subset, val_subset


def load_split(
    root: str | Path,
    *,
    train: bool = True,
    val_split: float = VAL_SPLIT,
    batch_size: int | None = None,
) -> tuple[DataLoader, DataLoader | None, Dataset]:
    """Load the class sub-folders of *root* and (when *train*) split into
    train/val. Returns (train_loader, val_loader, full_dataset).

    ``val_loader`` is None when *train* is False (the Testing folder is only
    consumed by the evaluation script, never by this function).
    """
    root = Path(root)
    dataset = MRIWarnDataset(ImageFolder(root=root, transform=_build_transform(augment=train)))
    inner_dataset = next(
        value for value in dataset.__dict__.values() if isinstance(value, ImageFolder)
    )
    if inner_dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"Expected dataset classes in order {CLASS_NAMES}, "
            f"found {inner_dataset.classes} under {root}."
        )

    if not train:
        return _parallel_loader(dataset, train=False, batch_size=batch_size), None, dataset

    train_subset, val_subset = stratified_split(dataset, val_split=val_split, seed=SEED)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size or BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=g,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size or BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        generator=g,
    )

    return train_loader, val_loader, dataset


def get_classes(root: str | Path) -> list[str]:
    """Return the class names in the dataset's folder order."""
    return list(ImageFolder(root=Path(root)).classes)


def count_images(root: str | Path) -> int:
    """Total sample count under *root* (Training or Testing)."""
    return len(ImageFolder(root=Path(root)).samples)
