"""
Sidebar Navigation & System Status Component.
Provides clean navigation across all 8 required application views along with dataset and database health indicators.
"""
import streamlit as st
from config import ASSETS_DIR
from database.database import get_sidebar_stats
from services.dataset_service import get_dataset_health_status

NAVIGATION_ITEMS = [
    ("Dashboard", ":material/dashboard:"),
    ("Evaluate Assignment", ":material/document_scanner:"),
    ("Evaluation History", ":material/history:"),
    ("Dataset Testing", ":material/science:"),
    ("Question Bank", ":material/quiz:"),
    ("Rubric Management", ":material/checklist:"),
    ("Analytics", ":material/bar_chart:"),
    ("Settings", ":material/tune:"),
]
NAVIGATION_NAMES = [name for name, _ in NAVIGATION_ITEMS]


def render_sidebar() -> str:
    """Renders the custom SaaS sidebar navigation and returns the currently selected page."""
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAVIGATION_NAMES:
        st.session_state["active_page"] = "Dashboard"

    with st.sidebar:
        logo_path = ASSETS_DIR / "logo.png"
        col_logo, col_title = st.columns([1, 3.2])
        with col_logo:
            if logo_path.exists():
                st.image(str(logo_path), width=48)
        with col_title:
            st.markdown(
                """
                <div style="padding-top:2px;">
                    <div style="font-weight:800; font-size:1.02rem; color:#FFFFFF; line-height:1.2;">EvalAI Studio</div>
                    <div style="font-size:0.73rem; color:#94A3B8; font-weight:500;">Academic OCR & NLP Grader</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<hr style='margin: 0.75rem 0; border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em; color:#94A3B8; font-weight:700; margin-bottom:0.45rem;'>Navigation</div>",
            unsafe_allow_html=True
        )

        # Custom SaaS button navigation with Material Symbols icons
        active = st.session_state["active_page"]
        for page_name, icon in NAVIGATION_ITEMS:
            is_active = (page_name == active)
            if st.button(
                page_name,
                key=f"nav_btn_{page_name}",
                icon=icon,
                type="primary" if is_active else "secondary",
                width="stretch"
            ):
                if not is_active:
                    st.session_state["active_page"] = page_name
                    st.rerun()

        st.markdown("<hr style='margin: 1rem 0; border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)

        # Quick System & Dataset Status Panel
        health = get_dataset_health_status()
        stats = get_sidebar_stats()
        pending_cnt = stats["pending_reviews"]

        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 0.85rem;">
                <div style="font-size:0.73rem; text-transform:uppercase; letter-spacing:0.06em; color:#38BDF8; font-weight:700; margin-bottom:0.45rem;">
                    System Status
                </div>
                <div style="font-size:0.8rem; color:#E2E8F0; margin-bottom:0.25rem; display:flex; justify-content:space-between;">
                    <span>Dataset Status:</span>
                    <span style="color:{'#4ADE80' if health['is_healthy'] else '#F87171'}; font-weight:600;">
                        {'Ready' if health['is_healthy'] else 'Check Data'}
                    </span>
                </div>
                <div style="font-size:0.8rem; color:#E2E8F0; margin-bottom:0.25rem; display:flex; justify-content:space-between;">
                    <span>Questions Active:</span>
                    <span style="font-weight:600;">{stats['questions_count']}</span>
                </div>
                <div style="font-size:0.8rem; color:#E2E8F0; margin-bottom:0.25rem; display:flex; justify-content:space-between;">
                    <span>Sample Images:</span>
                    <span style="font-weight:600;">{health['sample_images_count']}</span>
                </div>
                <div style="font-size:0.8rem; color:#E2E8F0; margin-bottom:0.25rem; display:flex; justify-content:space-between;">
                    <span>Total Evaluations:</span>
                    <span style="font-weight:600;">{stats['total_evaluations']}</span>
                </div>
                <div style="font-size:0.8rem; color:#E2E8F0; display:flex; justify-content:space-between;">
                    <span>Pending Reviews:</span>
                    <span style="color:#FBBF24; font-weight:600;">{pending_cnt}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div style="margin-top: 1.1rem; font-size: 0.73rem; color: #94A3B8; line-height: 1.4;">
                <b>Faculty Supervision Policy:</b><br>
                All AI scores are preliminary. Final marks remain under faculty control.
            </div>
            """,
            unsafe_allow_html=True
        )

    return st.session_state["active_page"]
