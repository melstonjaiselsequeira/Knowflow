"""
Page 6: Rubric Management.
Allows faculty to:
- View rubrics by question
- Add expected concepts
- Edit expected concepts and marks
- Delete rubric concepts
- View total rubric marks vs question maximum marks with automatic validation alignment badge
"""
from html import escape as html_escape
import streamlit as st
import pandas as pd

from database.database import (
    get_all_questions,
    get_rubrics_for_question,
    add_rubric_concept,
    update_rubric_concept,
    delete_rubric_concept
)
from components.metrics import render_hero_banner


def render_rubric_management_page() -> None:
    render_hero_banner(
        title="Marking Rubric Management",
        subtitle="Configure Expected Concepts and Point Allocations per Question for Explainable Grading",
        badge_text="Dynamic Rubric Engine"
    )

    questions = get_all_questions()
    if not questions:
        st.warning("No questions available. Please create a question in Question Bank first.")
        return

    q_labels = [f"{q['question_id']} — {q['question']} ({q['subject']} | Max: {float(q['maximum_marks']):g} marks)" for q in questions]
    selected_label = st.selectbox("Select Question to Manage Marking Rubric:", options=q_labels)
    selected_q = questions[q_labels.index(selected_label)]
    qid = selected_q["question_id"]
    q_max = float(selected_q["maximum_marks"])

    rubrics = get_rubrics_for_question(qid)
    total_rubric_marks = sum(float(r["marks"]) for r in rubrics)
    marks_aligned = abs(total_rubric_marks - q_max) < 1e-4

    # Question Reference & Rubric Total Validation Card
    align_badge = (
        f'<span class="status-badge badge-covered">Aligned ({total_rubric_marks:g} / {q_max:g} Marks)</span>'
        if marks_aligned
        else f'<span class="status-badge badge-missing">Mismatch: Rubric Total ({total_rubric_marks:g}) != Question Max ({q_max:g})</span>'
    )

    st.markdown(
        f"""
        <div class="saas-card">
            <div class="saas-card-header">
                <span>{html_escape(str(qid))}: {html_escape(str(selected_q['question']))}</span>
                {align_badge}
            </div>
            <div style="font-size:0.88rem; color:#334155; margin-bottom:0.4rem;">
                <b>Faculty Reference Answer:</b> {html_escape(str(selected_q['reference_answer']))}
            </div>
            <div style="font-size:0.82rem; color:#64748B;">
                Total Expected Concepts: <b>{len(rubrics)}</b> |
                Sum of Rubric Concept Marks: <b>{total_rubric_marks:g}</b> |
                Question Maximum Marks: <b>{q_max:g}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not marks_aligned:
        st.warning(
            f"Note: The sum of rubric concept marks ({total_rubric_marks:g}) does not match the question's maximum marks ({q_max:g}). "
            "Adjust concept marks below or add/remove concepts so they match."
        )

    # Editable List of Existing Rubric Concepts
    st.markdown(f"### Expected Rubric Concepts for {qid}")

    if not rubrics:
        st.info(f"No rubric concepts defined for {qid} yet. Add concepts below.")
    else:
        for idx, r in enumerate(rubrics, start=1):
            rid = r["rubric_id"]
            rc1, rc2, rc3, rc4 = st.columns([3.0, 1.1, 1.0, 0.9])
            with rc1:
                edited_concept = st.text_input(
                    f"Concept #{idx}",
                    value=r["concept_or_expected_point"],
                    key=f"rub_cpt_{rid}"
                )
            with rc2:
                edited_marks = st.number_input(
                    f"Marks #{idx}",
                    min_value=0.25,
                    max_value=50.0,
                    value=float(r["marks"]),
                    step=0.5,
                    key=f"rub_mk_{rid}"
                )
            with rc3:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if st.button("Save", key=f"rub_save_{rid}", icon=":material/save:", width="stretch"):
                    if update_rubric_concept(rid, edited_concept, edited_marks):
                        st.cache_data.clear()
                        st.success(f"Updated concept #{idx}!")
                        st.rerun()
            with rc4:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if st.button("Delete", key=f"rub_del_{rid}", icon=":material/delete:", width="stretch"):
                    if delete_rubric_concept(rid):
                        st.cache_data.clear()
                        st.success(f"Deleted concept #{idx}.")
                        st.rerun()

    st.markdown("---")
    st.markdown(f"### Add New Expected Concept to {qid}")
    with st.form(f"add_rubric_concept_form_{qid}"):
        ac1, ac2, ac3 = st.columns([3.0, 1.2, 1.2])
        with ac1:
            new_concept_str = st.text_input(
                "Expected Concept or Key Point (use '/' for direct synonyms, e.g., 'Artificial Intelligence / AI')",
                placeholder="e.g., neural network / architecture"
            )
        with ac2:
            new_concept_marks = st.number_input("Marks Allocation", min_value=0.25, max_value=50.0, value=1.0, step=0.5)
        with ac3:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            add_cpt_btn = st.form_submit_button("Add Concept", icon=":material/add:", width="stretch")

        if add_cpt_btn:
            if not new_concept_str.strip():
                st.error("Please enter an expected concept description.")
            else:
                if add_rubric_concept(qid, new_concept_str.strip(), float(new_concept_marks)):
                    st.cache_data.clear()
                    st.success(f"Added concept '{new_concept_str.strip()}' to {qid}!")
                    st.rerun()
