"""
Page 7: Faculty Analytics & Deep Insights.
Includes interactive Plotly visualizations for:
1. Average score by question
2. Concept mastery by question
3. Frequently missing concepts across cohort
4. Student performance distribution
5. Submission trends
6. Score distribution
7. Comparison between AI preliminary marks and faculty-final marks
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from database.database import get_all_evaluations
from components.metrics import render_hero_banner, render_dashboard_kpi_row
from components.charts import (
    chart_question_wise_average,
    chart_concept_mastery,
    chart_student_performance,
    chart_submission_trend,
    chart_marks_distribution,
    chart_relevance_distribution,
    PALETTE,
    _apply_common_layout
)


def render_analytics_page() -> None:
    render_hero_banner(
        title="Faculty Academic Analytics & Cohort Insights",
        subtitle="Deep-Dive Analysis of Concept Mastery, Frequently Missing Concepts, and AI vs Faculty Scoring Alignment",
        badge_text="Cohort Performance Intelligence"
    )

    evaluations = get_all_evaluations()
    if not evaluations:
        st.markdown(
            """
            <div class="empty-state-box">
                <div style="font-size:2.2rem; margin-bottom:0.4rem;">📊</div>
                <div class="empty-state-title">No Analytics Data Available Yet</div>
                <p style="font-size:0.9rem;">
                    Run evaluations on the <b>Evaluate Assignment</b> or <b>Dataset Testing</b> pages to unlock interactive faculty analytics.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    render_dashboard_kpi_row(evaluations)
    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Row 1: Average Score by Question + Concept Mastery by Question
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_question_wise_average(evaluations), width="stretch", key="an_q_avg")
        st.markdown('</div>', unsafe_allow_html=True)
    with r1_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_concept_mastery(evaluations), width="stretch", key="an_c_mast")
        st.markdown('</div>', unsafe_allow_html=True)

    # Row 2: Frequently Missing Concepts + AI Preliminary vs Faculty Final Marks Comparison
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        missing_counts = {}
        for ev in evaluations:
            qid = ev.get("question_id", "")
            for c in ev.get("concept_results", []):
                if c.get("status") != "Covered":
                    label = f"{qid}: {c.get('expected_concept', '')}"
                    missing_counts[label] = missing_counts.get(label, 0) + 1

        if missing_counts:
            m_df = pd.DataFrame(
                [{"Concept": k, "Miss Count": v} for k, v in missing_counts.items()]
            ).sort_values("Miss Count", ascending=True).tail(10)

            fig_miss = go.Figure(go.Bar(
                x=m_df["Miss Count"],
                y=m_df["Concept"],
                orientation="h",
                marker_color=PALETTE["red"],
                text=m_df["Miss Count"],
                textposition="auto"
            ))
            fig_miss.update_layout(xaxis_title="Number of Submissions Missing Concept")
            fig_miss = _apply_common_layout(fig_miss, "Top Frequently Missing Rubric Concepts", height=340)
            st.plotly_chart(fig_miss, width="stretch", key="an_freq_miss")
        else:
            st.info("No missing concepts recorded across evaluated submissions.")
        st.markdown('</div>', unsafe_allow_html=True)

    with r2_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        df_ev = pd.DataFrame(evaluations)
        y_top = max(
            5.0,
            float(df_ev["maximum_marks"].max()) if "maximum_marks" in df_ev.columns else 5.0,
            float(df_ev["preliminary_marks"].max()),
            float(df_ev["final_marks"].max()),
        )
        fig_ai_fac = go.Figure()
        fig_ai_fac.add_trace(go.Scatter(
            x=df_ev["evaluation_id"],
            y=df_ev["preliminary_marks"],
            mode="lines+markers",
            name="AI Preliminary Marks",
            line=dict(color=PALETTE["indigo"], width=2.5),
            marker=dict(size=8)
        ))
        fig_ai_fac.add_trace(go.Scatter(
            x=df_ev["evaluation_id"],
            y=df_ev["final_marks"],
            mode="lines+markers",
            name="Faculty Final Marks",
            line=dict(color=PALETTE["emerald"], width=2.5, dash="dot"),
            marker=dict(size=8)
        ))
        fig_ai_fac.update_layout(yaxis=dict(range=[0, round(y_top * 1.12, 1)], title="Marks"))
        fig_ai_fac = _apply_common_layout(fig_ai_fac, "Comparison: AI Preliminary Marks vs Faculty-Final Marks", height=340)
        st.plotly_chart(fig_ai_fac, width="stretch", key="an_ai_vs_fac")
        st.markdown('</div>', unsafe_allow_html=True)

    # Row 3: Student Performance Distribution + Score Distribution
    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_student_performance(evaluations), width="stretch", key="an_stu_perf")
        st.markdown('</div>', unsafe_allow_html=True)
    with r3_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_marks_distribution(evaluations), width="stretch", key="an_mk_dist")
        st.markdown('</div>', unsafe_allow_html=True)

    # Row 4: Submission Trends & Answer Relevance Distribution
    r4_c1, r4_c2 = st.columns(2)
    with r4_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_submission_trend(evaluations), width="stretch", key="an_sub_trend")
        st.markdown('</div>', unsafe_allow_html=True)
    with r4_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_relevance_distribution(evaluations), width="stretch", key="an_rel_dist")
        st.markdown('</div>', unsafe_allow_html=True)
