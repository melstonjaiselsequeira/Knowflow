"""
Main Entry Point for the Intelligent Student Assignment Evaluation Assistant.
Initializes dataset verification, SQLite schema & CSV seeding, custom SaaS CSS styling,
sidebar navigation, and routes to the 8 application views.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from config import ASSETS_DIR, ensure_dataset_available, logger
from database.database import init_database
from components.sidebar import render_sidebar
from pages.dashboard import render_dashboard_page
from pages.evaluate_assignment import render_evaluate_assignment_page
from pages.evaluation_history import render_evaluation_history_page
from pages.dataset_testing import render_dataset_testing_page
from pages.question_management import render_question_management_page
from pages.rubric_management import render_rubric_management_page
from pages.analytics import render_analytics_page
from pages.settings import render_settings_page


def load_custom_css() -> None:
    """Loads custom SaaS CSS styling from assets/styles.css."""
    css_file = ASSETS_DIR / "styles.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    logo_path = ASSETS_DIR / "logo.png"
    st.set_page_config(
        page_title="Intelligent Student Assignment Evaluation Assistant",
        page_icon=str(logo_path) if logo_path.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Automatic first-launch dataset & SQLite initialization
    if "db_initialized" not in st.session_state:
        ensure_dataset_available()
        init_database()
        st.session_state["db_initialized"] = True

    load_custom_css()
    active_page = render_sidebar()

    try:
        if active_page == "Dashboard":
            render_dashboard_page()
        elif active_page == "Evaluate Assignment":
            render_evaluate_assignment_page()
        elif active_page == "Evaluation History":
            render_evaluation_history_page()
        elif active_page == "Dataset Testing":
            render_dataset_testing_page()
        elif active_page == "Question Bank":
            render_question_management_page()
        elif active_page == "Rubric Management":
            render_rubric_management_page()
        elif active_page == "Analytics":
            render_analytics_page()
        elif active_page == "Settings":
            render_settings_page()
        else:
            render_dashboard_page()
    except Exception as e:
        logger.exception(f"Unhandled UI error on page {active_page}: {e}")
        st.error(f"An unexpected error occurred while rendering {active_page}: {str(e)}")


if __name__ == "__main__":
    main()
