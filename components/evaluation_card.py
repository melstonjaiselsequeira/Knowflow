"""
Explainable Evaluation Report & Interactive Faculty Review Component.
Displays:
- Prominent Supervision Disclaimer ("AI-generated preliminary evaluation — Faculty approval required.")
- Visual Preliminary & Final Score Showcase + Circular Gauge + Progress Bars
- Student ID, Question ID, Subject, Question Text, OCR Confidence
- Side-by-side Student Answer vs Faculty Reference Answer + Preprocessed Text & Keywords
- Explainable Comparison Report (TF-IDF Similarity, Semantic Similarity, Answer Relevance)
- Full Rubric Concept Breakdown Table with Evidence & Confidence
- Constructive Personalized Feedback
- Interactive Faculty Review & Override Form (edit OCR answer, edit question ID, edit individual rubric concepts,
  override total marks, edit feedback, add comments, Approve / Reject / Mark Pending)
- PDF Report Download Button
"""
from html import escape as html_escape
from typing import Dict, Any, Optional
import pandas as pd
import streamlit as st

from database.database import get_all_questions, update_faculty_review, get_evaluation_by_id, save_evaluation
from components.rubric_table import render_rubric_breakdown_table, get_status_badge_html
from components.charts import chart_score_gauge
from services.report_service import generate_evaluation_pdf
from services.evaluation_service import run_grading_pipeline


def _clear_review_widget_keys(key_prefix: str, eval_id: str) -> None:
    """Clears cached form widget keys for this evaluation so updated DB values render immediately."""
    prefixes = (
        f"{key_prefix}_cst_{eval_id}_",
        f"{key_prefix}_cmk_{eval_id}_",
        f"{key_prefix}_cev_{eval_id}_",
        f"{key_prefix}_use_override_{eval_id}",
        f"{key_prefix}_tot_override_{eval_id}",
    )
    for k in list(st.session_state.keys()):
        if any(k.startswith(p) for p in prefixes):
            del st.session_state[k]


def render_evaluation_report_card(
    eval_data: Dict[str, Any],
    original_image: Any = None,
    annotated_image: Any = None,
    key_prefix: str = "eval_card",
    allow_faculty_edit: bool = True
) -> Dict[str, Any]:
    """
    Renders the complete explainable evaluation report and interactive faculty review workflow.
    """
    eval_id = eval_data.get("evaluation_id", "PRELIM")
    student_id = eval_data.get("student_id", "UNKNOWN")
    question_id = eval_data.get("question_id", "Q1")
    subject = eval_data.get("subject", "General")
    question_text = eval_data.get("question_text", "")
    prelim_marks = float(eval_data.get("preliminary_marks", 0.0))
    final_marks = float(eval_data.get("final_marks", prelim_marks))
    max_marks = float(eval_data.get("maximum_marks", 5.0))
    pct = round((final_marks / max_marks) * 100.0, 1) if max_marks > 0 else 0.0
    review_status = eval_data.get("review_status", "Pending Review")
    relevance = eval_data.get("answer_relevance", "Relevant")
    ocr_conf = float(eval_data.get("ocr_confidence", 1.0))
    tfidf_sim = float(eval_data.get("tfidf_similarity", 0.0))
    sem_sim = float(eval_data.get("semantic_similarity", 0.0))

    # 1. Mandatory Faculty Supervision Banner
    status_cls = (
        "badge-approved" if review_status == "Approved"
        else ("badge-rejected" if review_status == "Rejected" else "badge-pending")
    )
    st.markdown(
        f"""
        <div class="supervision-banner">
            <div>
                <b>AI-generated preliminary evaluation — Faculty approval required.</b>
                <span style="font-weight:400; margin-left:6px;">
                    Final marks remain strictly under faculty supervision.
                </span>
            </div>
            <div>
                <span class="status-badge {status_cls}">Status: {review_status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 2. Top Score Showcase & Summary Row
    col_score, col_gauge, col_meta = st.columns([1.25, 1.35, 2.2])

    with col_score:
        st.markdown(
            f"""
            <div class="score-showcase">
                <div class="score-showcase-label">PRELIMINARY SCORE</div>
                <div class="score-showcase-value">{prelim_marks:g} / {max_marks:g}</div>
                <div class="score-showcase-pct">{round((prelim_marks / max(1.0, max_marks)) * 100.0, 1)}% Rubric Score</div>
                <hr style="border-color: rgba(255,255,255,0.15); margin: 0.75rem 0;">
                <div style="font-size:0.75rem; color:#C7D2FE; text-transform:uppercase; font-weight:700;">Final Supervised Score</div>
                <div style="font-size:1.55rem; font-weight:800; color:#4ADE80;">{final_marks:g} / {max_marks:g} ({pct}%)</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_gauge:
        st.plotly_chart(
            chart_score_gauge(final_marks, max_marks),
            width="stretch",
            key=f"{key_prefix}_gauge_{eval_id}"
        )

    with col_meta:
        rel_cls = (
            "badge-covered" if relevance == "Relevant"
            else ("badge-partial" if relevance == "Partially relevant" else "badge-missing")
        )
        st.markdown(
            f"""
            <div class="saas-card" style="height:100%; margin-bottom:0;">
                <div class="saas-card-header">
                    <span>Submission & Similarity Metrics</span>
                    <span class="status-badge {rel_cls}">{html_escape(str(relevance))}</span>
                </div>
                <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 0.55rem; font-size: 0.86rem;">
                    <div><span style="color:#64748B;">Evaluation ID:</span> <b>{html_escape(str(eval_id))}</b></div>
                    <div><span style="color:#64748B;">Student ID:</span> <b>{html_escape(str(student_id))}</b></div>
                    <div><span style="color:#64748B;">Question ID:</span> <b>{html_escape(str(question_id))} ({html_escape(str(subject))})</b></div>
                    <div><span style="color:#64748B;">OCR Confidence:</span> <b>{ocr_conf * 100:.1f}%</b></div>
                    <div><span style="color:#64748B;">TF-IDF Similarity:</span> <b>{tfidf_sim * 100:.1f}%</b></div>
                    <div><span style="color:#64748B;">Semantic Similarity:</span> <b>{sem_sim * 100:.1f}%</b></div>
                </div>
                <div style="margin-top:0.65rem; font-size:0.85rem; color:#1E293B; background:#F8FAFC; padding:0.5rem 0.7rem; border-radius:8px; border:1px solid #E2E8F0;">
                    <b>Question:</b> {html_escape(str(question_text))}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # 3. Progress Bars for Multi-Method Similarity & Score
    p_cols = st.columns(3)
    with p_cols[0]:
        st.caption(f"Rubric Concept Score ({pct}%)")
        st.progress(min(1.0, max(0.0, final_marks / max(1.0, max_marks))))
    with p_cols[1]:
        st.caption(f"Semantic Similarity ({sem_sim * 100:.1f}%) — Do not grade by similarity alone")
        st.progress(min(1.0, max(0.0, sem_sim)))
    with p_cols[2]:
        st.caption(f"TF-IDF Lexical Similarity ({tfidf_sim * 100:.1f}%)")
        st.progress(min(1.0, max(0.0, tfidf_sim)))

    # 4. Side-by-Side Answer Comparison & NLP Preprocessing Details
    col_ans, col_ref = st.columns(2)
    with col_ans:
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-card-header">
                    <span>OCR-Extracted Student Answer</span>
                    <span style="font-size:0.75rem; color:#64748B;">Image: {html_escape(str(eval_data.get('image_filename', '')))}</span>
                </div>
                <div style="font-size:0.93rem; color:#0F172A; line-height:1.55; background:#F8FAFC; padding:0.75rem; border-radius:8px; border-left:3px solid #4F46E5;">
                    {html_escape(str(eval_data.get('student_answer', '')))}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col_ref:
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-card-header">
                    <span>Faculty Reference Answer</span>
                    <span style="font-size:0.75rem; color:#166534;">Max Marks: {max_marks:g}</span>
                </div>
                <div style="font-size:0.93rem; color:#0F172A; line-height:1.55; background:#F0FDF4; padding:0.75rem; border-radius:8px; border-left:3px solid #10B981;">
                    {html_escape(str(eval_data.get('reference_answer', '')))}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Expandable NLP Preprocessing & Image Inspection
    with st.expander("Inspect NLP Preprocessing, Extracted Keywords & Answer Sheet Image", expanded=False, icon=":material/search:"):
        nlp_c1, nlp_c2 = st.columns(2)
        with nlp_c1:
            st.markdown("**Original OCR Answer Text:**")
            st.code(eval_data.get("student_answer", ""), language="text")
            st.markdown("**NLP Cleaned & Stopword-Filtered Answer (Negations Preserved):**")
            st.code(eval_data.get("cleaned_answer", ""), language="text")
        with nlp_c2:
            keywords = eval_data.get("extracted_keywords", [])
            matching_kw = set(eval_data.get("matching_keywords", []))
            st.markdown("**Important Technical Keywords & Phrases Extracted:**")
            if keywords:
                pills_html = "".join(
                    f'<span class="keyword-pill {"keyword-pill-match" if k in matching_kw else ""}">{html_escape(str(k))}</span>'
                    for k in keywords
                )
                st.markdown(pills_html, unsafe_allow_html=True)
                st.caption("Green pills indicate direct lexical overlap with the reference answer.")
            else:
                st.caption("No technical keywords extracted.")

            if original_image is not None or annotated_image is not None:
                st.markdown("**Uploaded Answer Sheet Preview:**")
                st.image(annotated_image if annotated_image is not None else original_image, width="stretch")

    # 5. Rubric Concept Breakdown Table
    st.markdown("#### Rubric-Based Concept Evaluation Breakdown")
    concept_results = eval_data.get("concept_results", [])
    render_rubric_breakdown_table(concept_results)

    # Covered vs Missing summary pills
    cov_list = [c["expected_concept"] for c in concept_results if c.get("status") == "Covered"]
    mis_list = [c["expected_concept"] for c in concept_results if c.get("status") != "Covered"]

    c_cov, c_mis = st.columns(2)
    with c_cov:
        cov_badges = "".join(f'<span class="keyword-pill keyword-pill-match">{html_escape(str(c))}</span>' for c in cov_list) or "<span style='color:#64748B; font-size:0.84rem;'>None</span>"
        st.markdown(f"**Concepts Covered ({len(cov_list)}/{len(concept_results)}):**<br>{cov_badges}", unsafe_allow_html=True)
    with c_mis:
        mis_badges = "".join(f'<span class="keyword-pill" style="background:#FEE2E2; color:#991B1B; border-color:#FCA5A5;">{html_escape(str(c))}</span>' for c in mis_list) or "<span style='color:#166534; font-size:0.84rem;'>All expected concepts covered!</span>"
        st.markdown(f"**Concepts Missing / Unmet ({len(mis_list)}/{len(concept_results)}):**<br>{mis_badges}", unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # 6. Personalized Feedback Display
    st.markdown(
        f"""
        <div class="saas-card" style="background: linear-gradient(135deg, #F8FAFC 0%, #EEF2FF 100%); border-color: #C7D2FE;">
            <div class="saas-card-header" style="border-bottom-color: #C7D2FE;">
                <span>Personalized Constructive Feedback</span>
                <span style="font-size:0.75rem; color:#4338CA;">Generated from Rubric Analysis</span>
            </div>
            <div style="font-size:0.92rem; color:#1E293B; line-height:1.6;">
                {html_escape(str(eval_data.get('feedback', '')))}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 7. PDF Export Button
    pdf_bytes = generate_evaluation_pdf(eval_data)
    st.download_button(
        label="Download Official PDF Evaluation Report",
        data=pdf_bytes,
        file_name=f"Evaluation_Report_{student_id}_{question_id}_{eval_id}.pdf",
        mime="application/pdf",
        icon=":material/picture_as_pdf:",
        key=f"{key_prefix}_pdf_btn_{eval_id}"
    )

    # 8. Interactive Faculty Supervision & Override Panel
    if allow_faculty_edit:
        st.markdown("---")
        st.markdown("#### Faculty Review, Marks Override & Approval Panel")
        st.caption(
            "Modify OCR-extracted answer text, change question ID, adjust individual rubric concept statuses/marks, "
            "override total marks, edit feedback, and Approve or Reject the evaluation."
        )

        questions_bank = get_all_questions()
        q_ids = [q["question_id"] for q in questions_bank] or [question_id]

        with st.form(key=f"{key_prefix}_faculty_form_{eval_id}"):
            f_col1, f_col2, f_col3 = st.columns([1.2, 1.2, 1.6])
            with f_col1:
                edit_sid = st.text_input("Student ID", value=student_id)
            with f_col2:
                q_idx = q_ids.index(question_id) if question_id in q_ids else 0
                edit_qid = st.selectbox("Question ID", options=q_ids, index=q_idx)
            with f_col3:
                status_opts = ["Pending Review", "Approved", "Rejected"]
                s_idx = status_opts.index(review_status) if review_status in status_opts else 0
                edit_status = st.selectbox("Faculty Approval Status", options=status_opts, index=s_idx)

            edit_ans = st.text_area("OCR-Extracted Student Answer (Editable by Faculty)", value=eval_data.get("student_answer", ""), height=80)

            st.markdown("**Individual Rubric Concept Verification & Marks Adjustment:**")
            updated_concepts = []
            concept_status_options = ["Covered", "Partially Covered", "Missing", "Faculty Review Required"]

            for idx, c in enumerate(concept_results):
                cc1, cc2, cc3, cc4 = st.columns([2.2, 1.6, 1.1, 2.1])
                with cc1:
                    st.markdown(f"<div style='padding-top:26px; font-weight:600; font-size:0.86rem;'>{idx+1}. {c.get('expected_concept')}</div>", unsafe_allow_html=True)
                with cc2:
                    cur_st = c.get("status", "Missing")
                    st_idx = concept_status_options.index(cur_st) if cur_st in concept_status_options else 2
                    new_st = st.selectbox(
                        f"Status #{idx+1}",
                        options=concept_status_options,
                        index=st_idx,
                        key=f"{key_prefix}_cst_{eval_id}_{idx}"
                    )
                with cc3:
                    c_max = float(c.get("max_marks", 1.0))
                    cur_m = float(c.get("marks_awarded", 0.0))
                    new_m = st.number_input(
                        f"Marks (/{c_max:g})",
                        min_value=0.0,
                        max_value=c_max,
                        value=min(c_max, max(0.0, cur_m)),
                        step=0.5,
                        key=f"{key_prefix}_cmk_{eval_id}_{idx}"
                    )
                with cc4:
                    new_ev = st.text_input(
                        f"Evidence #{idx+1}",
                        value=str(c.get("evidence", "None")),
                        key=f"{key_prefix}_cev_{eval_id}_{idx}"
                    )

                updated_concepts.append({
                    "rubric_id": c.get("rubric_id"),
                    "expected_concept": c.get("expected_concept"),
                    "status": new_st,
                    "marks_awarded": new_m,
                    "max_marks": c_max,
                    "evidence": new_ev,
                    "confidence": float(c.get("confidence", 1.0)),
                    "faculty_override": 1 if (new_st != c.get("status") or abs(new_m - float(c.get("marks_awarded", 0))) > 1e-4) else int(c.get("faculty_override", 0))
                })

            mo_col1, mo_col2 = st.columns(2)
            with mo_col1:
                use_manual_total = st.checkbox(
                    "Override Total Marks directly (instead of summing concept marks above)",
                    value=False,
                    key=f"{key_prefix}_use_override_{eval_id}"
                )
            with mo_col2:
                manual_total_marks = st.number_input(
                    f"Final Supervised Total Marks (out of {max_marks:g})",
                    min_value=0.0,
                    max_value=max_marks,
                    value=min(max_marks, max(0.0, final_marks)),
                    step=0.5,
                    key=f"{key_prefix}_tot_override_{eval_id}"
                )

            edit_feedback = st.text_area("Evaluation Feedback (Editable)", value=eval_data.get("feedback", ""), height=85)
            edit_comments = st.text_input("Faculty Reviewer Comments / Audit Notes", value=eval_data.get("faculty_comments", ""))

            btn_c1, btn_c2, btn_c3, btn_c4 = st.columns(4)
            with btn_c1:
                approve_clicked = st.form_submit_button("Approve Evaluation", icon=":material/check_circle:", width="stretch")
            with btn_c2:
                save_edits_clicked = st.form_submit_button("Save Faculty Changes", icon=":material/save:", width="stretch")
            with btn_c3:
                reject_clicked = st.form_submit_button("Reject Evaluation", icon=":material/cancel:", width="stretch")
            with btn_c4:
                regrade_clicked = st.form_submit_button("Re-run AI on Edited Text", icon=":material/refresh:", width="stretch")

            if approve_clicked or save_edits_clicked or reject_clicked:
                target_status = (
                    "Approved" if approve_clicked
                    else ("Rejected" if reject_clicked else edit_status)
                )
                calculated_concept_sum = sum(float(uc["marks_awarded"]) for uc in updated_concepts)
                chosen_final_marks = float(manual_total_marks) if use_manual_total else min(max_marks, calculated_concept_sum)

                ok = update_faculty_review(
                    evaluation_id=eval_id,
                    final_marks=chosen_final_marks,
                    review_status=target_status,
                    feedback=edit_feedback,
                    faculty_comments=edit_comments,
                    concept_updates=updated_concepts,
                    student_id=edit_sid,
                    question_id=edit_qid,
                    student_answer=edit_ans
                )
                if ok:
                    st.success(f"Faculty review saved! Status: {target_status} | Final Marks: {chosen_final_marks:g}/{max_marks:g}")
                    refreshed = get_evaluation_by_id(eval_id)
                    if refreshed:
                        eval_data.update(refreshed)
                    _clear_review_widget_keys(key_prefix, eval_id)
                    st.rerun()
                else:
                    st.error("Could not update evaluation record in database.")

            elif regrade_clicked:
                if not edit_ans.strip():
                    st.error("Student answer cannot be empty when re-running AI evaluation.")
                else:
                    re_eval = run_grading_pipeline(
                        student_id=edit_sid,
                        question_id=edit_qid,
                        student_answer=edit_ans.strip(),
                        ocr_confidence=ocr_conf,
                        ocr_raw_text=eval_data.get("ocr_raw_text", ""),
                        image_filename=eval_data.get("image_filename", "uploaded_image.png"),
                        auto_save=False
                    )
                    re_eval["evaluation_id"] = eval_id
                    save_evaluation(re_eval)
                    st.success("Re-evaluated edited student answer using AI rubric engine.")
                    refreshed = get_evaluation_by_id(eval_id)
                    eval_data.update(refreshed if refreshed else re_eval)
                    _clear_review_widget_keys(key_prefix, eval_id)
                    st.rerun()

    # 9. Faculty Review Audit Trail (if any reviews have been logged)
    review_history = eval_data.get("review_history", [])
    if review_history:
        with st.expander(f"Faculty Supervision Audit Trail ({len(review_history)} review{'s' if len(review_history) != 1 else ''})", expanded=False, icon=":material/history:"):
            hist_rows = [
                {
                    "Timestamp": r.get("timestamp"),
                    "Reviewer": r.get("reviewer_name"),
                    "AI Marks": r.get("original_ai_marks"),
                    "Faculty Marks": r.get("final_faculty_marks"),
                    "Status Transition": f"{r.get('previous_status', '')} → {r.get('new_status', '')}",
                    "Changes": r.get("changes_summary", ""),
                    "Comments": r.get("comments", "")
                }
                for r in review_history
            ]
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)

    return eval_data
