"""
Page 1: Executive Overview Dashboard.
Displays:
- 6 KPI Metric Cards (Total submissions, Evaluations completed, Average marks, Average score percentage,
  Pending faculty reviews, Approved evaluations)
- 6 Interactive Plotly Charts (Submission trend, Question-wise average score, Marks distribution,
  Concept mastery, Student performance, Relevant/partially relevant/irrelevant distribution)
- Recent evaluation activity table with quick action buttons
- Attractive Empty State with 1-click sample evaluation launcher if database has no evaluations yet.
"""
import streamlit as st
import pandas as pd

from database.database import get_all_evaluations, get_all_questions
from services.dataset_service import list_sample_answer_images
from services.evaluation_service import run_image_ocr_pipeline, run_grading_pipeline
from components.metrics import render_hero_banner, render_dashboard_kpi_row
from components.charts import (
    chart_submission_trend,
    chart_question_wise_average,
    chart_marks_distribution,
    chart_concept_mastery,
    chart_student_performance,
    chart_relevance_distribution
)


def render_dashboard_page() -> None:
    render_hero_banner(
        title="Intelligent Student Assignment Evaluation Assistant",
        subtitle="Explainable Computer Vision (OCR) & Natural Language Processing Rubric Assessment Dashboard",
        badge_text="Faculty Supervision Active"
    )

    evaluations = get_all_evaluations()
    render_dashboard_kpi_row(evaluations)
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Quick Action Toolbar
    act_c1, act_c2, act_c3 = st.columns([1.4, 1.6, 2.0])
    with act_c1:
        if st.button("➕ Evaluate New Answer Sheet", type="primary", use_container_width=True):
            st.session_state["active_page"] = "Evaluate Assignment"
            st.rerun()
    with act_c2:
        if st.button("🧪 Run Dataset Benchmark Validation", use_container_width=True):
            st.session_state["active_page"] = "Dataset Testing"
            st.rerun()
    with act_c3:
        sample_imgs = list_sample_answer_images()
        if st.button(f"⚡ Quick-Evaluate 3 Sample Answer Images (Demo Seed)", use_container_width=True):
            if sample_imgs:
                with st.spinner("Running real OCR & Rubric Evaluation on sample answer sheets..."):
                    demo_picks = sample_imgs[:3]
                    for img_p in demo_picks:
                        ocr_out = run_image_ocr_pipeline(img_p)
                        q_match = ocr_out.get("question_identification", {}).get("question_record")
                        qid = q_match["question_id"] if q_match else (ocr_out.get("question_id") or "Q1")
                        sid = ocr_out.get("student_id") or "MCA001"
                        run_grading_pipeline(
                            student_id=sid,
                            question_id=qid,
                            student_answer=ocr_out.get("student_answer", ""),
                            ocr_confidence=float(ocr_out.get("ocr_confidence", 0.9)),
                            ocr_raw_text=ocr_out.get("raw_text", ""),
                            image_filename=img_p.name,
                            auto_save=True
                        )
                st.success("Evaluated 3 sample answer sheets via OCR + Rubric Engine!")
                st.rerun()

    # Attractive Empty State if no evaluations exist yet
    if not evaluations:
        st.markdown(
            """
            <div class="empty-state-box">
                <div style="font-size:2.4rem; margin-bottom:0.5rem;">📑</div>
                <div class="empty-state-title">No Student Evaluations Recorded Yet</div>
                <p style="max-width:620px; margin: 0 auto 1rem auto; font-size:0.92rem; line-height:1.55;">
                    Upload a student answer-sheet image on the <b>Evaluate Assignment</b> page or click
                    <b>Quick-Evaluate 3 Sample Answer Images</b> above to populate real OCR + NLP rubric evaluations
                    and interactive analytics charts.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # 6 Required Charts Grid (3 rows x 2 columns)
    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_submission_trend(evaluations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with row1_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_question_wise_average(evaluations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_marks_distribution(evaluations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with row2_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_concept_mastery(evaluations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    row3_c1, row3_c2 = st.columns(2)
    with row3_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_student_performance(evaluations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with row3_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_relevance_distribution(evaluations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Recent Evaluation Activity Table
    st.markdown("### 🕒 Recent Evaluation Activity")
    recent_rows = []
    for ev in evaluations[:10]:
        recent_rows.append({
            "Evaluation ID": ev.get("evaluation_id"),
            "Student ID": ev.get("student_id"),
            "Question": f"{ev.get('question_id')} ({ev.get('subject')})",
            "Preliminary AI": f"{float(ev.get('preliminary_marks', 0)):g} / {float(ev.get('maximum_marks', 5)):g}",
            "Final Marks": f"{float(ev.get('final_marks', 0)):g} / {float(ev.get('maximum_marks', 5)):g}",
            "Score %": f"{float(ev.get('percentage', 0)):.1f}%",
            "Relevance": ev.get("answer_relevance"),
            "OCR Conf": f"{float(ev.get('ocr_confidence', 0))*100:.1f}%",
            "Review Status": ev.get("review_status"),
            "Timestamp": ev.get("created_at")
        })

    st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
