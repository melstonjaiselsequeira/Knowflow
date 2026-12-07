"""
Reusable KPI Metric Cards and Hero Banner Components.
"""
from typing import List, Dict, Any
import streamlit as st


def render_hero_banner(title: str, subtitle: str, badge_text: str = "AI-Assisted Faculty Supervision") -> None:
    """Renders the top SaaS hero banner for a page."""
    st.markdown(
        f"""
        <div class="app-hero-banner">
            <div>
                <h1 class="app-hero-title">{title}</h1>
                <p class="app-hero-subtitle">{subtitle}</p>
            </div>
            <div class="app-hero-badge">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_metric_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent_color: str = "#4F46E5"
) -> None:
    """Renders a styled SaaS metric card with a colored left border accent."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-card-accent" style="background-color: {accent_color};"></div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_dashboard_kpi_row(evaluations: List[Dict[str, Any]]) -> None:
    """
    Renders the 6 required dashboard metric cards:
    - Total submissions
    - Evaluations completed
    - Average marks
    - Average score percentage
    - Pending faculty reviews
    - Approved evaluations
    """
    total_sub = len(evaluations)
    completed = sum(1 for e in evaluations if e.get("review_status") in ("Approved", "Pending Review", "Rejected"))
    pending = sum(1 for e in evaluations if e.get("review_status") == "Pending Review")
    approved = sum(1 for e in evaluations if e.get("review_status") == "Approved")

    if total_sub > 0:
        avg_marks = sum(float(e.get("final_marks", e.get("preliminary_marks", 0.0))) for e in evaluations) / total_sub
        avg_max = sum(float(e.get("maximum_marks", 5.0)) for e in evaluations) / total_sub
        avg_pct = sum(float(e.get("percentage", 0.0)) for e in evaluations) / total_sub
        avg_marks_str = f"{avg_marks:.2f} / {avg_max:g}"
        avg_pct_str = f"{avg_pct:.1f}%"
    else:
        avg_marks_str = "0.00 / 5"
        avg_pct_str = "0.0%"

    cols = st.columns(6)
    with cols[0]:
        render_metric_card("Total Submissions", str(total_sub), "Uploaded answer sheets", "#4F46E5")
    with cols[1]:
        render_metric_card("Evaluations Completed", str(completed), "OCR + NLP graded", "#7C3AED")
    with cols[2]:
        render_metric_card("Average Marks", avg_marks_str, "Across all submissions", "#06B6D4")
    with cols[3]:
        render_metric_card("Average Score %", avg_pct_str, "Mean mastery score", "#10B981")
    with cols[4]:
        render_metric_card("Pending Reviews", str(pending), "Awaiting faculty action", "#F59E0B")
    with cols[5]:
        render_metric_card("Approved Evaluations", str(approved), "Finalized by faculty", "#16A34A")
