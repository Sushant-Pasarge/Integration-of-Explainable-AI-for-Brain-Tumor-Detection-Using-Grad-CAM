"""Reusable UI building blocks shared by every page."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import streamlit as st

from components.styles import CSS
from src.config import DEVICE, DISCLAIMER, MODEL_CHECKPOINTS, MODEL_PATH, MODEL_VERSION
from src.metrics import (
    TEST_ACCURACY_PCT,
    TRANSFER_MODEL_INFO,
    load_transfer_evaluation,
    transfer_model_status,
)
from src.utils import LABELS

_TRANSFER_PROCESSES: dict[str, subprocess.Popen] = {}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(icon: str, title: str, subtitle: str, eyebrow: str = "Research dashboard") -> None:
    st.markdown(
        f"""
        <div class="hero">
          <span class="eyebrow">{eyebrow}</span>
          <h1>{icon} {title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def disclaimer_banner(text: str = DISCLAIMER) -> None:
    st.markdown(f'<div class="disclaimer-banner">⚠️ {text}</div>', unsafe_allow_html=True)


def section(icon: str, title: str, lead: str | None = None) -> None:
    st.markdown(
        f'<div class="section-title"><span class="ico">{icon}</span>{title}</div>',
        unsafe_allow_html=True,
    )
    if lead:
        st.markdown(f'<p class="section-lead">{lead}</p>', unsafe_allow_html=True)


def step_title(num: int, title: str) -> None:
    st.markdown(
        f'<div class="section-title"><span class="step">{num}</span>{title}</div>',
        unsafe_allow_html=True,
    )


def _card_html(item: dict) -> str:
    icon = f'<div class="card-icon">{item["icon"]}</div>' if item.get("icon") else ""
    badge = (
        f' <span class="badge badge-{item["badge_kind"]}">{item["badge"]}</span>'
        if item.get("badge")
        else ""
    )
    foot = f'<div class="card-foot">{item["foot"]}</div>' if item.get("foot") else ""
    return (
        f'<div class="card">{icon}'
        f"<h4>{item['title']}{badge}</h4>"
        f"<p>{item['body']}</p>{foot}</div>"
    )


def cards(items: list[dict], columns: int = 3) -> None:
    """Responsive card grid built from Streamlit columns."""
    for start in range(0, len(items), columns):
        row = items[start : start + columns]
        cols = st.columns(columns, gap="medium")
        for col, item in zip(cols, row):
            with col:
                st.markdown(_card_html(item), unsafe_allow_html=True)


def transfer_model_status_cards(
    columns: Sequence | None = None,
) -> None:
    """Render VGG16 and AlexNet cards from their persisted run status/results."""
    model_columns = columns or st.columns(2, gap="medium")
    for column, (model_name, info) in zip(
        model_columns,
        TRANSFER_MODEL_INFO.items(),
        strict=True,
    ):
        result = load_transfer_evaluation(model_name)
        status = transfer_model_status(model_name)
        raw_status = status.get("status", "not_trained")
        process = _TRANSFER_PROCESSES.get(model_name)
        process_running = process is not None and process.poll() is None
        if process is not None and not process_running:
            del _TRANSFER_PROCESSES[model_name]

        if result is not None:
            label, badge_kind = "Completed", "ok"
        elif process_running or raw_status in {
            "preparing_data",
            "loading_pretrained_weights",
            "extracting_features",
            "training",
            "evaluation_pending",
            "evaluating",
        }:
            label, badge_kind = "Training", "training"
        elif raw_status in {"failed", "evaluation_failed", "evaluation_missing"}:
            label, badge_kind = "Failed", "failed"
        else:
            label, badge_kind = "Not Started", "info"

        with column:
            with st.container(border=True):
                title_column, badge_column = st.columns([3, 1])
                with title_column:
                    st.markdown(f"### {info['label']}")
                with badge_column:
                    st.markdown(
                        f'<span class="badge badge-{badge_kind}">{label}</span>',
                        unsafe_allow_html=True,
                    )

                trained_from_scratch = (
                    model_name == "vgg16"
                    and (
                        status.get("pretrained") is False
                        or result is not None
                        and result.get("pretrained") is False
                    )
                )
                if trained_from_scratch:
                    st.caption("Trained from scratch · not pretrained")
                else:
                    st.caption(info["backbone"])

                if result is not None:
                    st.caption(
                        f"Evaluated on {result['eval_images']:,} held-out scans."
                    )
                    metric_columns = st.columns(2, gap="small")
                    metrics = (
                        ("Accuracy", result["accuracy"]),
                        ("Macro precision", result["precision"]["macro"]),
                        ("Macro recall", result["recall"]["macro"]),
                        ("Macro F1", result["f1"]["macro"]),
                    )
                    for index, (metric_name, value) in enumerate(metrics):
                        with metric_columns[index % 2]:
                            st.metric(metric_name, f"{value * 100:.2f}%")
                    continue

                if label == "Training":
                    if process_running and raw_status not in {
                        "preparing_data",
                        "loading_pretrained_weights",
                        "extracting_features",
                        "training",
                        "evaluation_pending",
                        "evaluating",
                    }:
                        st.caption("Training process started; waiting for run status.")
                    elif raw_status == "training":
                        completed = int(status.get("epochs_completed", 0))
                        total = int(status.get("max_epochs", 0))
                        if total > 0:
                            st.progress(min(max(completed / total, 0.0), 1.0))
                            st.caption(f"Training epoch {completed} of {total}.")
                        else:
                            st.caption("Training is in progress.")
                    elif raw_status == "extracting_features":
                        completed = int(status.get("feature_batches_completed", 0))
                        total = int(status.get("feature_batches_total", 0))
                        if total > 0:
                            st.progress(min(max(completed / total, 0.0), 1.0))
                            split_name = status.get("current_split", "dataset")
                            st.caption(
                                f"Extracting {split_name} features: "
                                f"{completed} of {total} batches."
                            )
                        else:
                            st.caption("Preparing model features.")
                    else:
                        phase_messages = {
                            "preparing_data": "Preparing the training data.",
                            "loading_pretrained_weights": "Loading model weights.",
                            "evaluation_pending": (
                                "Training finished; held-out evaluation is pending."
                            ),
                            "evaluating": "Evaluating on the held-out Testing partition.",
                        }
                        st.caption(
                            phase_messages.get(
                                raw_status,
                                "Training is in progress.",
                            )
                        )
                    if st.button(
                        "Refresh status",
                        key=f"refresh_{model_name}_status",
                        width="stretch",
                    ):
                        st.rerun()
                    continue

                if label == "Failed":
                    error = str(status.get("error", "")).strip()
                    error_lower = error.lower()
                    if "getaddrinfo failed" in error_lower or "urlopen" in error_lower:
                        message = (
                            "Could not download pretrained weights because of an "
                            "internet/DNS connection issue."
                        )
                    elif error:
                        message = error.splitlines()[0]
                        if len(message) > 180:
                            message = f"{message[:177]}..."
                    elif raw_status == "evaluation_missing":
                        message = (
                            "Training is recorded, but completed evaluation metrics "
                            "are missing."
                        )
                    elif raw_status == "evaluation_failed":
                        message = "Held-out evaluation did not complete."
                    else:
                        message = "The training run did not complete."
                    st.error(message)
                    evaluation_retry = raw_status in {
                        "evaluation_failed",
                        "evaluation_missing",
                    } and Path(
                        status.get(
                            "checkpoint",
                            MODEL_CHECKPOINTS[model_name],
                        )
                    ).is_file()
                    button_label = (
                        "Retry evaluation" if evaluation_retry else "Retry training"
                    )
                    command_kind = "evaluation" if evaluation_retry else "training"
                else:
                    st.caption("No training run has been recorded.")
                    button_label = "Start training"
                    command_kind = "training"

                if st.button(
                    button_label,
                    key=f"{command_kind}_{model_name}_run",
                    type="primary",
                    width="stretch",
                ):
                    _launch_transfer_process(model_name, command_kind, info["label"])


def _launch_transfer_process(
    model_name: str,
    command_kind: str,
    model_label: str,
) -> None:
    """Start training/evaluation without blocking Streamlit's script thread."""
    process = _TRANSFER_PROCESSES.get(model_name)
    if process is not None and process.poll() is None:
        st.info(f"{model_label} is already running.")
        return

    module = "training.main" if command_kind == "training" else "training.evaluate"
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", module, model_name],
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        st.error(f"Could not start {model_label} {command_kind}: {exc}")
        return

    _TRANSFER_PROCESSES[model_name] = process
    st.rerun()


def stats(items: list[dict], columns: int = 4) -> None:
    cols = st.columns(columns, gap="medium")
    for col, item in zip(cols, items):
        with col:
            sub = f'<div class="sub">{item["sub"]}</div>' if item.get("sub") else ""
            st.markdown(
                f'<div class="stat"><div class="label">{item["label"]}</div>'
                f'<div class="value">{item["value"]}</div>{sub}</div>',
                unsafe_allow_html=True,
            )


def pending_panel(
    title: str,
    description: str,
    bullets: list[str] | None = None,
    badge_text: str = "Pending",
) -> None:
    """Explicitly-marked not-implemented / not-recorded block."""
    list_html = ""
    if bullets:
        list_html = "<ul>" + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>"
    st.markdown(
        f'<div class="pending"><div class="pending-head">'
        f'<span class="badge badge-pending">{badge_text}</span>'
        f'<span class="pending-title">{title}</span></div>'
        f"<p>{description}</p>{list_html}</div>",
        unsafe_allow_html=True,
    )


def provenance(text: str) -> None:
    st.markdown(f'<div class="provenance">📌 {text}</div>', unsafe_allow_html=True)


def chips(items: list[str]) -> None:
    st.markdown(
        '<div class="chips">' + "".join(f'<span class="chip">{i}</span>' for i in items) + "</div>",
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


def confidence_color(p: float) -> str:
    if p >= 0.85:
        return "var(--good)"
    if p >= 0.6:
        return "var(--warn)"
    return "var(--bad)"


def confidence_label(p: float) -> str:
    if p >= 0.85:
        return "High confidence"
    if p >= 0.6:
        return "Medium confidence"
    return "Low confidence"


def probability_bars(probs, top_idx: int) -> None:
    rows = []
    for i, label in enumerate(LABELS):
        pct = float(probs[i]) * 100
        color = (
            "linear-gradient(90deg, var(--accent), var(--accent-2))"
            if i == top_idx
            else "rgba(255,255,255,0.18)"
        )
        rows.append(
            f'<div class="prob-row">'
            f'<div class="name">{label}</div>'
            f'<div class="bar"><div style="width:{max(pct, 0.5)}%; background:{color};"></div></div>'
            f'<div class="pct">{pct:.1f}%</div>'
            f"</div>"
        )
    st.markdown("\n".join(rows), unsafe_allow_html=True)


def require_model() -> bool:
    if MODEL_PATH.exists():
        return True
    st.error(f"Model file not found at `{MODEL_PATH}`. Cannot run inference.")
    return False


def sidebar_header() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="side-brand">'
            '<span class="mark">🧠</span>'
            '<div><div class="name">Brain MRI</div>'
            '<div class="sub">Research Dashboard</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )


def sidebar_footer() -> None:
    with st.sidebar:
        st.markdown("---")
        st.markdown("#### 🏗️ Active model")
        selected_model = st.session_state.get("prediction_model", "custom_cnn")
        if (
            selected_model not in TRANSFER_MODEL_INFO
            or not MODEL_CHECKPOINTS[selected_model].is_file()
        ):
            selected_model = "custom_cnn"
        if selected_model == "custom_cnn":
            model_label = MODEL_VERSION
            architecture = "4 conv blocks → FC(512) → FC(num_classes)"
            test_status = f"**Test accuracy:** {TEST_ACCURACY_PCT}% (measured)"
        else:
            model_label = TRANSFER_MODEL_INFO[selected_model]["label"]
            architecture = TRANSFER_MODEL_INFO[selected_model]["backbone"]
            result = load_transfer_evaluation(selected_model)
            if result is not None:
                test_status = (
                    f"**Test accuracy:** {result['accuracy'] * 100:.2f}% "
                    f"on {result['eval_images']} scans"
                )
            else:
                status = transfer_model_status(selected_model)
                test_status = f"**Evaluation:** {status.get('message', status['status'])}"
        st.markdown(
            f"`{model_label}` · {architecture}  \n"
            f"**Input:** 224×224 RGB · **Device:** `{DEVICE.upper()}`  \n"
            f"{test_status}"
        )
        st.markdown("#### 🏷️ Classes")
        st.markdown("  \n".join(f"`{i}` · {label}" for i, label in enumerate(LABELS)))
        st.markdown("#### 📚 Resources")
        st.page_link("views/model_performance.py", label="Model performance", icon="📊")
        st.page_link("views/dataset_explorer.py", label="Dataset explorer", icon="🗂️")

        if st.button("🔄 Start over", width="stretch"):
            for key in ("mri_bytes", "mri_source"):
                st.session_state.pop(key, None)
            st.rerun()

        st.markdown(
            '<p class="side-note">⚠️ Educational and research use only. '
            "Not a medical device.</p>",
            unsafe_allow_html=True,
        )


__all__ = [
    "cards",
    "chips",
    "confidence_color",
    "confidence_label",
    "disclaimer_banner",
    "inject_css",
    "note",
    "page_header",
    "pending_panel",
    "probability_bars",
    "provenance",
    "require_model",
    "section",
    "sidebar_footer",
    "sidebar_header",
    "stats",
    "step_title",
    "transfer_model_status_cards",
]
