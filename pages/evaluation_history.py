"""
Page 3: Evaluation History & Audit Log.
Allows faculty to:
- Search by Student ID
- Filter by Question ID
- Filter by Date Range
- Filter by Approval Status (Pending Review, Approved, Rejected)
- Filter by Score Range
- View full Evaluation Details & Reopen for Faculty Review
- Download individual PDF Reports or export filtered history as CSV
"""
from datetime import datetime
import streamlit as st
import pandas as pd

from config import ANSWER_IMAGES_DIR
from database.database import get_all_evaluations, get_all_questions, delete_evaluation
from services.report_service import evaluations_to_csv_bytes, generate_evaluation_pdf
from components.metrics import render_hero_banner
from components.evaluation_card import render_evaluation_report_card
from core.image_processing import load_image


def render_evaluation_history_page() -> None:
    render_hero_banner(
        title="Evaluation History & Faculty Supervision Log",
        subtitle="Search, Filter, Reopen, Approve, and Export Past Assignment Evaluations",
        badge_text="SQLite Persistent Audit Trail"
    )

    evaluations = get_all_evaluations()
    questions = get_all_questions()
    q_ids = ["All"] + [q["question_id"] for q in questions]

    if not evaluations:
        st.markdown(
            """
            <div class="empty-state-box">
                <div class="empty-state-title">No Evaluation History Available</div>
                <p style="font-size:0.9rem;">
                    Evaluations performed on the <b>Evaluate Assignment</b> or <b>Dataset Testing</b> pages will appear here automatically.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # Filter Bar
    st.markdown('<div class="saas-card">', unsafe_allow_html=True)
    st.markdown('<div class="saas-card-header"><span>Search & Filter Evaluations</span></div>', unsafe_allow_html=True)

    f1, f2, f3, f4, f5 = st.columns([1.3, 1.0, 1.2, 1.3, 1.3])
    with f1:
        search_sid = st.text_input("Search Student ID", placeholder="e.g., MCA001")
    with f2:
        filter_qid = st.selectbox("Filter Question", options=q_ids)
    with f3:
        filter_status = st.selectbox(
            "Approval Status",
            options=["All", "Pending Review", "Approved", "Rejected"]
        )
    with f4:
        max_possible_score = max(
            5.0,
            max((float(e.get("maximum_marks", 5.0)) for e in evaluations), default=5.0),
            max((float(e.get("final_marks", 0.0)) for e in evaluations), default=5.0),
        )
        score_range = st.slider(
            "Final Score Range",
            min_value=0.0,
            max_value=max_possible_score,
            value=(0.0, max_possible_score),
            step=0.5
        )
    with f5:
        all_dates = [
            datetime.strptime(str(e["created_at"])[:10], "%Y-%m-%d").date()
            for e in evaluations
            if e.get("created_at") and len(str(e.get("created_at"))) >= 10
        ]
        if all_dates:
            min_d, max_d = min(all_dates), max(all_dates)
            date_filter = st.date_input("Filter by Date Range", value=(min_d, max_d))
        else:
            date_filter = None

    st.markdown('</div>', unsafe_allow_html=True)

    # Apply filters
    filtered = []
    for ev in evaluations:
        if search_sid.strip() and search_sid.strip().upper() not in str(ev.get("student_id", "")).upper():
            continue
        if filter_qid != "All" and str(ev.get("question_id")) != filter_qid:
            continue
        if filter_status != "All" and str(ev.get("review_status")) != filter_status:
            continue
        fm = float(ev.get("final_marks", 0.0))
        if fm < score_range[0] or fm > score_range[1]:
            continue
        if date_filter and isinstance(date_filter, (list, tuple)) and len(date_filter) == 2:
            try:
                ev_d = datetime.strptime(str(ev["created_at"])[:10], "%Y-%m-%d").date()
                if ev_d < date_filter[0] or ev_d > date_filter[1]:
                    continue
            except Exception:
                pass
        filtered.append(ev)

    # Summary & CSV Export Bar
    top_c1, top_c2 = st.columns([2.5, 1.2])
    with top_c1:
        st.markdown(f"**Showing {len(filtered)} of {len(evaluations)} evaluations**")
    with top_c2:
        csv_bytes = evaluations_to_csv_bytes(filtered)
        st.download_button(
            label="Export Filtered History (CSV)",
            data=csv_bytes,
            file_name=f"evaluation_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch"
        )

    if not filtered:
        st.warning("No evaluations match your current filter criteria.")
        return

    # Table View
    table_rows = []
    for ev in filtered:
        table_rows.append({
            "Evaluation ID": ev.get("evaluation_id"),
            "Student ID": ev.get("student_id"),
            "Question": ev.get("question_id"),
            "Subject": ev.get("subject"),
            "AI Prelim Marks": float(ev.get("preliminary_marks", 0.0)),
            "Final Marks": float(ev.get("final_marks", 0.0)),
            "Max Marks": float(ev.get("maximum_marks", 5.0)),
            "Score %": f"{float(ev.get('percentage', 0.0)):.1f}%",
            "Relevance": ev.get("answer_relevance"),
            "Status": ev.get("review_status"),
            "Date": ev.get("created_at")
        })

    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    # Reopen / Inspect Individual Evaluation
    st.markdown("---")
    st.markdown("### :material/manage_search: Reopen & Inspect Evaluation Details")

    eval_options = [
        f"{ev['evaluation_id']} | {ev['student_id']} — {ev['question_id']} ({ev['final_marks']:g}/{ev['maximum_marks']:g}) [{ev['review_status']}]"
        for ev in filtered
    ]
    sel_col1, sel_col2 = st.columns([3.2, 1.0])
    with sel_col1:
        selected_label = st.selectbox("Select Evaluation Record to Reopen / Edit / Export PDF:", options=eval_options)
    selected_idx = eval_options.index(selected_label)
    selected_eval = filtered[selected_idx]

    with sel_col2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Delete Record", icon=":material/delete:", width="stretch"):
            delete_evaluation(selected_eval["evaluation_id"])
            st.success(f"Deleted evaluation {selected_eval['evaluation_id']}.")
            st.rerun()

    # Load associated image if available in data/answer_images
    orig_img = None
    img_fname = selected_eval.get("image_filename", "")
    if img_fname:
        candidate_path = ANSWER_IMAGES_DIR / img_fname
        if candidate_path.exists():
            orig_img, _ = load_image(candidate_path)

    render_evaluation_report_card(
        eval_data=selected_eval,
        original_image=orig_img,
        key_prefix=f"hist_{selected_eval['evaluation_id']}",
        allow_faculty_edit=True
    )
