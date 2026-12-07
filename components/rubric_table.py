"""
Rubric Breakdown Table Component.
Renders explainable rubric concept tables with color-coded status pills, evidence quotes,
marks awarded, and confidence badges.
"""
from html import escape as html_escape
from typing import List, Dict, Any
import streamlit as st
import pandas as pd


def get_status_badge_html(status: str) -> str:
    """Returns a styled HTML badge for a concept evaluation status."""
    s = (status or "Missing").strip()
    if s == "Covered":
        cls = "badge-covered"
    elif s == "Partially Covered":
        cls = "badge-partial"
    elif s == "Faculty Review Required":
        cls = "badge-review"
    else:
        cls = "badge-missing"
    return f'<span class="status-badge {cls}">{html_escape(s)}</span>'


def render_rubric_breakdown_table(concept_results: List[Dict[str, Any]]) -> None:
    """
    Renders an explainable HTML rubric breakdown table displaying:
    - Expected Concept
    - Status (Covered / Partially Covered / Missing / Faculty Review Required)
    - Marks Awarded / Max Marks
    - Evidence from Student Answer
    - Confidence
    """
    if not concept_results:
        st.info("No rubric concept evaluation rows available.")
        return

    rows_html = []
    for idx, c in enumerate(concept_results, start=1):
        concept = html_escape(str(c.get("expected_concept", "")))
        status = c.get("status", "Missing")
        badge = get_status_badge_html(status)
        awarded = float(c.get("marks_awarded", 0.0))
        max_m = float(c.get("max_marks", 1.0))
        evidence = html_escape(str(c.get("evidence", "None")))
        conf = float(c.get("confidence", 0.0)) * 100.0
        override_tag = (
            ' <span style="font-size:0.68rem; color:#4F46E5; font-weight:700;">(Faculty Edited)</span>'
            if c.get("faculty_override") else ""
        )

        rows_html.append(
            f"""
            <tr style="border-bottom: 1px solid #E2E8F0;">
                <td style="padding: 10px 12px; font-weight: 600; color: #0F172A;">{idx}. {concept}{override_tag}</td>
                <td style="padding: 10px 12px;">{badge}</td>
                <td style="padding: 10px 12px; font-weight: 700; color: #1E1B4B;">{awarded:g} / {max_m:g}</td>
                <td style="padding: 10px 12px; font-style: italic; color: #334155;">{evidence}</td>
                <td style="padding: 10px 12px; color: #475569; font-weight: 600;">{conf:.0f}%</td>
            </tr>
            """
        )

    table_html = f"""
    <div style="overflow-x:auto; border: 1px solid #E2E8F0; border-radius: 10px; background: #FFFFFF; margin-bottom: 0.75rem;">
        <table style="width:100%; border-collapse: collapse; font-size: 0.86rem; text-align: left;">
            <thead>
                <tr style="background: #1E1B4B; color: #FFFFFF;">
                    <th style="padding: 10px 12px;">Expected Rubric Concept</th>
                    <th style="padding: 10px 12px;">Status</th>
                    <th style="padding: 10px 12px;">Marks</th>
                    <th style="padding: 10px 12px;">Evidence from Student Answer</th>
                    <th style="padding: 10px 12px;">Confidence</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)
