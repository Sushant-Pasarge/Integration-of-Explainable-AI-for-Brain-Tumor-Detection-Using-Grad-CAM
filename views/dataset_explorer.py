"""Dataset Explorer — classes, preprocessing, samples and measured statistics."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd
import streamlit as st

from components.ui import (
    cards,
    chips,
    disclaimer_banner,
    page_header,
    provenance,
    section,
    stats,
)
from src.config import (
    DATASET_NAME,
    DATASET_URL,
    INFERENCE_TRANSFORMS,
    INPUT_SIZE,
    SUPPORTED_CLASSES,
    TRAIN_AUGMENTATIONS,
)
from src.inference import list_sample_images
from src.metrics import EVAL_IMAGES, TEST_ACCURACY_PCT, class_support
from src.utils import count_class_images
from training.config import CLASS_DISPLAY_NAMES, CLASS_NAMES, TESTING_DIR, TRAINING_DIR

page_header(
    "🗂️",
    "Dataset Explorer",
    "What the model was trained on, how images are prepared, which scans ship with "
    "the repository, and live statistics from the Training and Testing folders.",
)
disclaimer_banner()

stats(
    [
        {"label": "Dataset", "value": "Kaggle", "sub": "Brain Tumor MRI Dataset"},
        {"label": "Classes", "value": "4", "sub": "No Tumor · Pituitary · Glioma · Meningioma"},
        {"label": "Input size", "value": f"{INPUT_SIZE[0]}×{INPUT_SIZE[1]}", "sub": "RGB, ImageNet normalisation"},
        {"label": "Evaluation split", "value": f"{EVAL_IMAGES}", "sub": "Held-out scans used for the reported metrics"},
    ]
)

section("📚", "Dataset")
st.markdown(
    f"**{DATASET_NAME}** — a public Kaggle collection of brain MRI scans grouped by "
    f"diagnosis. Source: [{DATASET_URL}]({DATASET_URL}).\n\n"
    "The training notebook reads the dataset's `Training/` and `Testing/` folders, "
    "derives each label from its parent directory name, and splits the `Testing/` "
    f"partition 50/50 into validation and test sets. The reported metrics use that "
    f"{EVAL_IMAGES}-image test half."
)
chips(["Brain MRI scans", "Common image formats supported", "4 diagnosis folders", "Images only — no patient metadata in the pipeline"])

section("🏷️", "Supported classes")
cards(
    [
        {
            "icon": "⚪" if item["label"] == "No Tumor" else "🔴",
            "title": f'{item["label"]} <span class="badge badge-info">class {item["index"]}</span>',
            "body": item["description"],
        }
        for item in SUPPORTED_CLASSES
    ],
    columns=2,
)

section(
    "🔧",
    "Preprocessing pipeline",
    "Training-time augmentation is taken from the training notebook; the inference "
    "pipeline is the one this app uses (src/inference.py).",
)
col_train, col_infer = st.columns(2, gap="large")
with col_train:
    st.markdown("**Training transforms**")
    st.code("\n".join(TRAIN_AUGMENTATIONS), language="text")
    st.caption("Applied only while training — not during inference.")
with col_infer:
    st.markdown("**Inference transforms**")
    st.code("\n".join(INFERENCE_TRANSFORMS), language="text")
    st.caption("Exactly the pipeline used on this dashboard for uploads and samples.")

st.markdown(
    "Uploaded scans are converted to RGB, resized to 224×224, scaled to `[0, 1]` and "
    "normalised with ImageNet statistics "
    "(`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)."
)

section(
    "🖼️",
    "Bundled sample scans",
    "Three scans ship with the repository for the one-click sample buttons. Their "
    "true labels are not stored with the files, so none are claimed here.",
)
samples = list_sample_images()
sample_cols = st.columns(len(samples))
for idx, (col, (name, data)) in enumerate(zip(sample_cols, samples), start=1):
    with col:
        st.image(data, caption=f"Sample {idx} · `sample/{name}`", width="stretch")

section(
    "📊",
    "Recorded statistics",
    f"Per-class support in the {EVAL_IMAGES}-image evaluation split, derived from the "
    "measured confusion matrix in the training notebook.",
)
support_df = pd.DataFrame(
    [
        {
            "Class": row["Class"],
            "Support (scans)": row["Support"],
            "Class accuracy (%)": row["Class accuracy (%)"],
        }
        for row in class_support()
    ]
)
st.dataframe(support_df, hide_index=True, width="stretch")

provenance(
    f"Support sums to {EVAL_IMAGES} scans and per-class accuracy reproduces the overall "
    f"{TEST_ACCURACY_PCT}% test accuracy reported by the notebook. Figures are measured, "
    "not estimated."
)

training_counts, missing_training = count_class_images(TRAINING_DIR, CLASS_NAMES)
testing_counts, missing_testing = count_class_images(TESTING_DIR, CLASS_NAMES)
training_total = sum(training_counts.values())
testing_total = sum(testing_counts.values())
dataset_total = training_total + testing_total

section(
    "📊",
    "Full Training/Testing partition counts",
    "Counts are scanned from the current dataset directories and include supported "
    "image files only. Non-image files are ignored.",
)
stats(
    [
        {"label": "Training images", "value": f"{training_total:,}", "sub": "Dataset/Training"},
        {"label": "Testing images", "value": f"{testing_total:,}", "sub": "Dataset/Testing"},
        {"label": "Total images", "value": f"{dataset_total:,}", "sub": "Training + Testing"},
        {"label": "Classes", "value": str(len(CLASS_NAMES)), "sub": "Expected class folders"},
    ]
)

class_order = [CLASS_DISPLAY_NAMES[name] for name in CLASS_NAMES]
training_values = []
testing_values = []
class_totals = []
for class_name in CLASS_NAMES:
    train_count = training_counts[class_name]
    test_count = testing_counts[class_name]
    training_values.append(train_count)
    testing_values.append(test_count)
    class_totals.append(train_count + test_count)

partition_rows = [
    {
        "Class": CLASS_DISPLAY_NAMES[class_name],
        "Training images": training_counts[class_name],
        "Testing images": testing_counts[class_name],
        "Total images": training_counts[class_name] + testing_counts[class_name],
    }
    for class_name in CLASS_NAMES
]
partition_df = pd.DataFrame(partition_rows)
st.dataframe(partition_df, hide_index=True, width="stretch")

chart_col, distribution_col = st.columns(2, gap="large")
with chart_col:
    st.markdown("**Training vs testing images by class**")
    positions = list(range(len(class_order)))
    bar_width = 0.36
    figure, axis = plt.subplots(figsize=(8, 4.4))
    figure.patch.set_facecolor("#101827")
    axis.set_facecolor("#101827")
    training_bars = axis.bar(
        [position - bar_width / 2 for position in positions],
        training_values,
        width=bar_width,
        label="Training",
        color="#36CFC9",
        edgecolor="#101827",
        linewidth=0.8,
    )
    testing_bars = axis.bar(
        [position + bar_width / 2 for position in positions],
        testing_values,
        width=bar_width,
        label="Testing",
        color="#8B7CF6",
        edgecolor="#101827",
        linewidth=0.8,
    )
    axis.bar_label(training_bars, fmt="%d", padding=3, color="#D7DEEA", fontsize=8)
    axis.bar_label(testing_bars, fmt="%d", padding=3, color="#D7DEEA", fontsize=8)
    axis.set_xticks(positions, class_order)
    axis.set_ylabel("Number of images", color="#D7DEEA")
    axis.set_ylim(0, max(training_values + testing_values + [1]) * 1.16)
    axis.grid(axis="y", color="#64748B", alpha=0.25)
    axis.set_axisbelow(True)
    axis.tick_params(colors="#D7DEEA", labelsize=8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#64748B")
    axis.legend(frameon=False, labelcolor="#D7DEEA", loc="upper right")
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

with distribution_col:
    st.markdown("**Overall class distribution**")
    figure, axis = plt.subplots(figsize=(8, 4.4))
    figure.patch.set_facecolor("#101827")
    axis.set_facecolor("#101827")
    class_colors = ["#36CFC9", "#8B7CF6", "#F5A742", "#F06C8B"]
    bars = axis.barh(class_order, class_totals, color=class_colors, height=0.62)
    axis.invert_yaxis()
    maximum = max(class_totals + [1])
    axis.set_xlim(0, maximum * 1.34)
    for bar, count in zip(bars, class_totals, strict=True):
        share = count / dataset_total if dataset_total else 0
        axis.text(
            count + maximum * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}  ({share:.1%})",
            va="center",
            color="#D7DEEA",
            fontsize=9,
        )
    axis.set_xlabel("Images across Training and Testing", color="#D7DEEA")
    axis.grid(axis="x", color="#64748B", alpha=0.25)
    axis.set_axisbelow(True)
    axis.tick_params(colors="#D7DEEA", labelsize=9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#64748B")
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

missing_directories = missing_training + missing_testing
if missing_directories:
    st.warning(
        "Some dataset directories are missing, so their counts are shown as zero: "
        + ", ".join(f"`{path}`" for path in missing_directories)
    )
else:
    provenance(
        f"Scanned {dataset_total:,} supported image files across both partitions. "
        "Class distribution combines Training and Testing counts."
    )

