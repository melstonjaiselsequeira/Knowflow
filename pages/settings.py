"""
Page 8: System Settings & Threshold Configuration.
Allows faculty/administrators to configure:
- OCR confidence warning threshold
- Concept covered & partial semantic similarity thresholds
- Question fallback matching threshold
- Enable / disable pretrained SentenceTransformer semantic model (with instant offline fallback mode)
- Enable / disable partial concept credit
- OCR engine preference (Auto, EasyOCR, PaddleOCR, Tesseract)
- Database maintenance (Reset questions/rubrics to default CSVs, Clear evaluation history)
"""
import streamlit as st

from config import DEFAULT_SETTINGS
from database.database import (
    get_settings,
    save_settings,
    init_database,
    clear_all_evaluations
)
from services.dataset_service import get_dataset_health_status
from components.metrics import render_hero_banner


def render_settings_page() -> None:
    render_hero_banner(
        title="System Configuration & AI Engine Settings",
        subtitle="Configure Rubric Thresholds, OCR Engine Preferences, Semantic Model Fallback, and Database Reset",
        badge_text="Local CPU Execution Ready"
    )

    current_settings = get_settings()

    with st.form("system_settings_form"):
        st.markdown("### Rubric Evaluation & NLP Thresholds")
        c1, c2 = st.columns(2)
        with c1:
            ocr_warn = st.slider(
                "OCR Low-Confidence Warning Threshold",
                min_value=0.40,
                max_value=0.95,
                value=float(current_settings.get("ocr_confidence_warning_threshold", 0.75)),
                step=0.05,
                help="Triggers a warning banner if OCR confidence falls below this threshold."
            )
            covered_thresh = st.slider(
                "Concept Covered Similarity Threshold",
                min_value=0.50,
                max_value=0.95,
                value=float(current_settings.get("concept_covered_threshold", 0.68)),
                step=0.02
            )
            partial_thresh = st.slider(
                "Concept Partial Match Threshold",
                min_value=0.30,
                max_value=0.80,
                value=float(current_settings.get("concept_partial_threshold", 0.48)),
                step=0.02
            )

        with c2:
            q_match_thresh = st.slider(
                "Fallback Question Identification Threshold (TF-IDF)",
                min_value=0.15,
                max_value=0.80,
                value=float(current_settings.get("question_match_threshold", 0.35)),
                step=0.05
            )
            enable_sem = st.checkbox(
                "Enable SentenceTransformer Semantic Model (all-MiniLM-L6-v2)",
                value=bool(current_settings.get("enable_semantic_model", True)),
                help="When unchecked or offline, uses the deterministic Hybrid Synonym-Semantic TF-IDF Fallback."
            )
            enable_partial = st.checkbox(
                "Award Partial Credit (0.5 marks) for Partially Covered Rubric Concepts",
                value=bool(current_settings.get("enable_partial_credit", False))
            )
            strict_irr = st.checkbox(
                "Strict Context Relevance Filter (Prevent single accidental keywords in off-topic answers from earning marks)",
                value=bool(current_settings.get("strict_irrelevant_filter", True))
            )

        st.markdown("---")
        st.markdown("### OCR Engine Configuration")
        ocr_opts = ["auto", "easyocr", "paddleocr", "tesseract"]
        cur_ocr = str(current_settings.get("ocr_engine_preference", "auto"))
        ocr_idx = ocr_opts.index(cur_ocr) if cur_ocr in ocr_opts else 0
        ocr_pref = st.selectbox(
            "Preferred OCR Backend (CPU Mode)",
            options=ocr_opts,
            index=ocr_idx,
            help="'auto' uses EasyOCR as primary and automatically falls back to PaddleOCR/Tesseract if needed."
        )

        save_btn = st.form_submit_button("Save Configuration Settings", icon=":material/save:", width="stretch")
        if save_btn:
            updated = {
                "ocr_confidence_warning_threshold": ocr_warn,
                "concept_covered_threshold": covered_thresh,
                "concept_partial_threshold": partial_thresh,
                "question_match_threshold": q_match_thresh,
                "enable_semantic_model": enable_sem,
                "enable_partial_credit": enable_partial,
                "strict_irrelevant_filter": strict_irr,
                "ocr_engine_preference": ocr_pref,
            }
            if save_settings(updated):
                st.success("Configuration saved to SQLite database!")
                st.rerun()
            else:
                st.error("Failed to save configuration settings.")

    st.markdown("---")
    st.markdown("### Dataset & Database Maintenance")
    m_c1, m_c2, m_c3 = st.columns(3)
    with m_c1:
        if st.button("Restore Default Thresholds", icon=":material/restart_alt:", width="stretch"):
            if save_settings(DEFAULT_SETTINGS):
                st.success("Restored default configuration thresholds.")
                st.rerun()
            else:
                st.error("Failed to restore default thresholds.")
    with m_c2:
        if st.button("Re-Seed Questions & Rubrics from Original CSVs", icon=":material/sync:", width="stretch"):
            if init_database(force_reseed=True):
                st.cache_data.clear()
                st.success("Questions and Rubrics re-seeded from questions.csv and marking_rubric.csv!")
                st.rerun()
            else:
                st.error("Failed to re-seed questions and rubrics from CSVs. Check logs for details.")
    with m_c3:
        confirm_clear = st.checkbox("Confirm clearing all evaluation history", key="confirm_clear_evals")
        if st.button("Clear All Evaluation History", disabled=not confirm_clear, icon=":material/delete_sweep:", width="stretch"):
            if clear_all_evaluations():
                st.success("All evaluation records cleared from SQLite.")
                st.rerun()
            else:
                st.error("Failed to clear evaluation history.")

    # Display Dataset Health Diagnostic Summary
    health = get_dataset_health_status()
    st.markdown("### Dataset & Environment Diagnostic Status")
    st.json(health)
