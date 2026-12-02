"""Brain MRI Tumor Classification — multi-page research dashboard.

Entry point. All page content lives in ``views/``; shared styling and widgets
live in ``components/``; model, inference and metrics live in ``src/``.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from components.styles import CSS
from components.ui import sidebar_footer, sidebar_header
from src.config import APP_TAGLINE, APP_TITLE

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": f"{APP_TITLE} — {APP_TAGLINE}.",
    },
)

# Global dark-theme CSS applies to every page.
st.markdown(CSS, unsafe_allow_html=True)

PAGES = [
    st.Page(
        "views/dashboard.py",
        title="Dashboard",
        icon="🏠",
        default=True,
    ),
    st.Page(
        "views/tumor_detection.py",
        title="Tumor Detection",
        icon="🔬",
    ),
    st.Page(
        "views/explainable_ai.py",
        title="Explainable AI",
        icon="🧠",
    ),
    st.Page(
        "views/model_comparison.py",
        title="Model Comparison",
        icon="⚖️",
    ),
    st.Page(
        "views/model_performance.py",
        title="Model Performance",
        icon="📊",
    ),
    st.Page(
        "views/dataset_explorer.py",
        title="Dataset Explorer",
        icon="🗂️",
    ),
    st.Page(
        "views/about.py",
        title="About Project",
        icon="ℹ️",
    ),
]

# Sidebar order: brand → navigation → model/resources footer.
sidebar_header()
navigation = st.navigation(PAGES, position="sidebar")
sidebar_footer()

navigation.run()
