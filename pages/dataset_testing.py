"""
Page 4: Dataset Testing & Benchmark Validation Mode.
Uses the 24 sample answer images in answer_images/ and executes:
1. Load sample image
2. OCR the image
3. Extract student ID, question ID, question text, and student answer
4. Evaluate using the real rubric evaluation engine
5. ONLY AFTER prediction, compare predicted marks and relevance category with benchmark expected marks in student_answers.csv
6. Calculate and display validation metrics, confusion matrix, score distribution chart, per-question performance, and CSV export.
"""
from datetime import datetime
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from core.validation_engine import run_benchmark_validation
from components.metrics import render_hero_banner, render_metric_card
from components.charts import chart_confusion_matrix, PALETTE, _apply_common_layout


def render_dataset_testing_page() -> None:
    render_hero_banner(
        title="Dataset Benchmark Testing & Validation Suite",
        subtitle="End-to-End Automated Validation on 24 Answer-Sheet Images (Strict Post-Prediction Benchmark Comparison)",
        badge_text="Zero Benchmark Leakage Guaranteed"
    )

    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-header">
                <span>Benchmark Validation Protocol</span>
                <span class="status-badge badge-review">24 Answer Images · 8 Questions</span>
            </div>
            <div style="font-size:0.88rem; color:#334155; line-height:1.55;">
                This testing mode loads the actual PNG images from <code>data/answer_images/</code>, performs live OCR extraction,
                identifies the question, preprocesses the OCR-extracted answer, and computes rubric-based preliminary marks.
                <b>Benchmark labels</b> (<code>expected_marks_out_of_5</code>, <code>expected_category</code>, and
                <code>student_answer_text_for_validation_only</code>) are strictly isolated and compared <b>only after</b> predictions are generated.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.6, 1.5, 1.4])
    with ctrl_c1:
        save_to_history = st.checkbox(
            "Also save all 24 evaluated samples into SQLite Evaluation History",
            value=True
        )
    with ctrl_c2:
        run_full_btn = st.button(
            "Run Full 24-Image OCR + Rubric Benchmark Suite",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch"
        )
    with ctrl_c3:
        run_quick_btn = st.button(
            "Quick Test (First 6 Images)",
            icon=":material/bolt:",
            width="stretch"
        )

    if run_full_btn or run_quick_btn:
        limit = 6 if run_quick_btn else None
        progress_bar = st.progress(0.0, text="Initializing OCR & Rubric Evaluation Engine...")

        def _update_prog(current: int, total: int, msg: str):
            progress_bar.progress(current / max(1, total), text=f"[{current}/{total}] {msg}")

        with st.spinner("Executing live OCR and Rubric Evaluation across benchmark answer images..."):
            val_output = run_benchmark_validation(
                limit=limit,
                progress_callback=_update_prog,
                save_to_db=save_to_history
            )
            st.session_state["benchmark_validation_output"] = val_output
        progress_bar.empty()
        st.success(f"Completed benchmark validation on {val_output['metrics'].get('total_samples', 0)} answer-sheet images!")

    if "benchmark_validation_output" not in st.session_state:
        st.info("Click **Run Full 24-Image OCR + Rubric Benchmark Suite** above to execute the validation pipeline and view metrics.")
        return

    val_output = st.session_state["benchmark_validation_output"]
    metrics = val_output.get("metrics", {})
    results_df: pd.DataFrame = val_output.get("results_df", pd.DataFrame())
    per_q_df: pd.DataFrame = val_output.get("per_question_df", pd.DataFrame())
    conf_matrix = val_output.get("confusion_matrix", {})

    if results_df.empty:
        st.warning("No validation results generated.")
        return

    # Row 1: 4 Primary Accuracy KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card(
            "Mean Absolute Error (MAE)",
            f"{metrics.get('mae', 0.0):.3f}",
            f"RMSE: {metrics.get('rmse', 0.0):.3f} marks (out of 5)",
            "#4F46E5"
        )
    with k2:
        render_metric_card(
            "Exact Score Accuracy",
            f"{metrics.get('exact_score_accuracy_pct', 0.0):.1f}%",
            f"Within ±1 Mark: {metrics.get('within_1_mark_accuracy_pct', 0.0):.1f}%",
            "#10B981"
        )
    with k3:
        render_metric_card(
            "Relevance Category Acc",
            f"{metrics.get('category_accuracy_pct', 0.0):.1f}%",
            "Relevant / Partial / Irrelevant",
            "#7C3AED"
        )
    with k4:
        render_metric_card(
            "OCR Text Accuracy",
            f"{metrics.get('ocr_text_similarity_pct', 0.0):.1f}%",
            f"Avg OCR Confidence: {metrics.get('avg_ocr_confidence_pct', 0.0):.1f}%",
            "#06B6D4"
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Row 2: OCR ID Extraction KPI Cards
    id_c1, id_c2, id_c3 = st.columns(3)
    with id_c1:
        render_metric_card(
            "Student ID Extraction Accuracy",
            f"{metrics.get('student_id_accuracy_pct', 0.0):.1f}%",
            f"Tested on {metrics.get('total_samples', 0)} images",
            "#16A34A"
        )
    with id_c2:
        render_metric_card(
            "Question ID Extraction Accuracy",
            f"{metrics.get('question_id_accuracy_pct', 0.0):.1f}%",
            "Direct OCR + Fallback Match",
            "#2563EB"
        )
    with id_c3:
        render_metric_card(
            "Total Samples Validated",
            str(metrics.get("total_samples", 0)),
            "Live Image → OCR → Rubric Marks",
            "#F59E0B"
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Row 3: Charts (Confusion Matrix & Predicted vs Benchmark Marks Distribution)
    ch_c1, ch_c2 = st.columns(2)
    with ch_c1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_confusion_matrix(conf_matrix), width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    with ch_c2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        # Predicted vs Benchmark Score Comparison Chart
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            x=results_df["image_filename"],
            y=results_df["benchmark_marks"],
            name="Benchmark Expected Marks",
            marker_color=PALETTE["cyan"]
        ))
        fig_comp.add_trace(go.Bar(
            x=results_df["image_filename"],
            y=results_df["predicted_marks"],
            name="AI Rubric Predicted Marks",
            marker_color=PALETTE["indigo"]
        ))
        fig_comp.update_layout(barmode="group", yaxis=dict(range=[0, 5.5], title="Marks"))
        fig_comp = _apply_common_layout(fig_comp, "Predicted vs Benchmark Expected Marks per Sample Image", height=340)
        st.plotly_chart(fig_comp, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    # Row 4: Per-Question Performance Breakdown
    st.markdown("### Per-Question Validation Performance")
    if not per_q_df.empty:
        pq_col1, pq_col2 = st.columns([1.3, 1.7])
        with pq_col1:
            display_pq = per_q_df.rename(columns={
                "expected_question_id": "Question ID",
                "samples": "Samples",
                "avg_predicted_marks": "Avg Predicted",
                "avg_benchmark_marks": "Avg Benchmark",
                "mae": "MAE",
                "exact_accuracy": "Exact Score Acc (%)",
                "category_accuracy": "Category Acc (%)",
                "ocr_accuracy": "OCR Text Acc (%)"
            })
            st.dataframe(display_pq, width="stretch", hide_index=True)
        with pq_col2:
            fig_pq = go.Figure()
            fig_pq.add_trace(go.Bar(
                x=per_q_df["expected_question_id"],
                y=per_q_df["avg_benchmark_marks"].round(2),
                name="Avg Benchmark Marks",
                marker_color=PALETTE["emerald"],
                text=per_q_df["avg_benchmark_marks"].round(2),
                textposition="auto"
            ))
            fig_pq.add_trace(go.Bar(
                x=per_q_df["expected_question_id"],
                y=per_q_df["avg_predicted_marks"].round(2),
                name="Avg Predicted Marks",
                marker_color=PALETTE["violet"],
                text=per_q_df["avg_predicted_marks"].round(2),
                textposition="auto"
            ))
            fig_pq.update_layout(barmode="group", yaxis=dict(range=[0, 5.5], title="Average Marks"))
            fig_pq = _apply_common_layout(fig_pq, "Per-Question Average Predicted vs Benchmark Score", height=300)
            st.plotly_chart(fig_pq, width="stretch")

    # Row 5: Detailed Sample-by-Sample Validation Table & CSV Export
    st.markdown("### Detailed Sample-by-Sample Validation Results Table")
    csv_val_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Dataset Validation Report as CSV",
        data=csv_val_bytes,
        file_name=f"dataset_validation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        icon=":material/download:"
    )

    display_cols = [
        "image_filename", "expected_student_id", "ocr_student_id", "student_id_correct",
        "expected_question_id", "ocr_question_id", "question_id_correct",
        "predicted_marks", "benchmark_marks", "marks_difference", "exact_score_match",
        "predicted_category", "expected_category", "category_correct",
        "ocr_text_accuracy", "ocr_confidence", "ocr_extracted_answer"
    ]
    st.dataframe(results_df[display_cols], width="stretch", hide_index=True)
