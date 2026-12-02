"""Model comparison using only completed, persisted evaluation results."""

from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from components.ui import (
    cards,
    disclaimer_banner,
    page_header,
    provenance,
    section,
    transfer_model_status_cards,
)
from src.metrics import (
    comparison_models,
    load_custom_curve_evaluation,
)

page_header(
    "⚖️",
    "Model Comparison",
    "Compare the shipped Custom CNN with VGG16 and AlexNet baselines. VGG16 "
    "automatically falls back to scratch training if ImageNet weights cannot be "
    "downloaded; metrics appear only after held-out evaluation is complete.",
)
disclaimer_banner()

rows = comparison_models()
table_rows = []
for source_row in rows:
    row = dict(source_row)
    for metric in (
        "Test accuracy (%)",
        "Macro Precision (%)",
        "Macro Recall (%)",
        "Macro F1 (%)",
    ):
        value = row[metric]
        row[metric] = "—" if value is None else f"{value:.2f}"
    table_rows.append(row)

section(
    "📋",
    "Measured comparison",
    "The transfer models use the same Training/Testing folders and class order. "
    "Their test metrics are read from the completed evaluation artifacts.",
)
st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

custom_evaluation = load_custom_curve_evaluation()
provenance(
    "All three models use the same complete `Dataset/Testing` folder."
    if custom_evaluation is not None
    else (
        "Custom CNN metrics currently come from the notebook's 656-scan held-out "
        "split; VGG16 and AlexNet use the complete `Dataset/Testing` folder."
    )
)

evaluated_rows = [
    row
    for row in rows
    if row["Test accuracy (%)"] is not None and row["Test images"] is not None
]
image_counts: dict[int, int] = {}
for row in evaluated_rows:
    image_counts[row["Test images"]] = image_counts.get(row["Test images"], 0) + 1

section("📊", "Evaluation metric comparison")
if image_counts:
    comparable_image_count = max(image_counts, key=image_counts.get)
    comparable_rows = [
        row for row in evaluated_rows
        if row["Test images"] == comparable_image_count
    ]
else:
    comparable_rows = []

if len(comparable_rows) >= 2:
    chart_df = pd.DataFrame(
        [
            {
                "Model": row["Model"],
                "Accuracy": row["Test accuracy (%)"],
                "Macro precision": row["Macro Precision (%)"],
                "Macro recall": row["Macro Recall (%)"],
                "Macro F1": row["Macro F1 (%)"],
            }
            for row in comparable_rows
        ]
    ).set_index("Model")
    figure, axis = plt.subplots(figsize=(11, 5))
    chart_df.plot(kind="bar", ax=axis, width=0.82)
    axis.set_title(
        f"Model metrics on the same {comparable_image_count}-image test set"
    )
    axis.set_xlabel("")
    axis.set_ylabel("Score (%)")
    axis.set_ylim(0, 100)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Metric", loc="lower right")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
else:
    st.info(
        "A fair comparison chart will appear after at least two models have "
        "completed evaluation on the same number of test images."
    )

section("🧱", "Model status and run metrics")
status_columns = st.columns(3, gap="medium")
with status_columns[0]:
    cards(
        [
            {
                "icon": "🧠",
                "title": "Custom CNN",
                "badge": "Completed",
                "badge_kind": "ok",
                "body": "Existing four-block CNN checkpoint, retained unchanged.",
                "foot": "Results remain sourced from the executed project notebook.",
            }
        ],
        columns=1,
    )
transfer_model_status_cards(status_columns[1:])

section("🧪", "Training and evaluation protocol")
st.markdown(
    "- **Training data:** `Dataset/Training`, stratified into an 80/20 "
    "train/validation split with a fixed seed.\n"
    "- **Held-out evaluation:** `Dataset/Testing`, used only after training "
    "and validation-based checkpoint selection.\n"
    "- **Transfer learning:** ImageNet convolutional features are frozen and a "
    "new four-class head is trained. If VGG16 weights cannot be downloaded, "
    "the full VGG16 network is instead trained from scratch and labeled as such.\n"
    "- **Preprocessing:** RGB resize to 224×224 and ImageNet normalization; "
    "training augmentations are applied only to the training split.\n"
    "- **Reporting:** accuracy, macro/weighted precision, recall and F1, "
    "per-class results, confusion matrix, ROC-AUC and training curves are "
    "saved with each model's checkpoint."
)
