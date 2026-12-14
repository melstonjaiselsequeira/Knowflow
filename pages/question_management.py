"""
Page 5: Question Bank Management.
Allows faculty to:
- View all questions in a clean searchable table & cards
- Search questions by keyword, ID, or subject
- Add new questions (with default 5-concept rubric option)
- Edit existing questions (subject, question text, reference answer, maximum marks)
- Delete questions with explicit confirmation
All changes update SQLite and keep questions.csv synchronized.
"""
import streamlit as st
import pandas as pd

from database.database import (
    get_all_questions,
    upsert_question,
    delete_question,
    count_evaluations_for_question,
    get_rubrics_for_question,
    add_rubric_concept
)
from components.metrics import render_hero_banner


def render_question_management_page() -> None:
    render_hero_banner(
        title="Faculty Question Bank Management",
        subtitle="Add, Edit, Search, and Maintain Reference Questions, Subject Domains & Maximum Marks",
        badge_text="Synchronized with SQLite & CSV"
    )

    questions = get_all_questions()

    # Top Search & Add New Question Expander
    col_search, col_subj = st.columns([2.2, 1.2])
    with col_search:
        search_query = st.text_input("Search Question ID, Question Text, or Reference Answer", placeholder="Type keyword (e.g., NLP, CNN, segmentation)...")
    with col_subj:
        all_subjects = ["All Subjects"] + sorted(list({q.get("subject", "General") for q in questions}))
        selected_subject = st.selectbox("Filter by Subject", options=all_subjects)

    with st.expander("Add New Question to Question Bank", expanded=False, icon=":material/add_circle:"):
        with st.form("add_question_form"):
            nq_c1, nq_c2, nq_c3 = st.columns([1.0, 1.5, 1.0])
            with nq_c1:
                new_qid = st.text_input("Question ID (e.g., Q9)", value=f"Q{len(questions) + 1}")
            with nq_c2:
                new_subject = st.text_input("Subject Domain", value="NLP")
            with nq_c3:
                new_max_marks = st.number_input("Maximum Marks", min_value=1.0, max_value=100.0, value=5.0, step=1.0)

            new_question_text = st.text_input("Question Text", placeholder="e.g., What is word embedding in NLP?")
            new_ref_answer = st.text_area("Faculty Reference Answer", placeholder="Enter the comprehensive faculty model answer...", height=90)
            initial_concepts_str = st.text_input(
                "Optional: Initial Rubric Concepts (comma-separated, 1 mark each)",
                placeholder="e.g., vector representation, semantic meaning, dense vectors, similar words, dimensional space"
            )

            add_submitted = st.form_submit_button("Save New Question", icon=":material/save:", width="stretch")
            if add_submitted:
                if not new_qid.strip() or not new_question_text.strip() or not new_ref_answer.strip():
                    st.error("Question ID, Question Text, and Reference Answer are required.")
                else:
                    ok = upsert_question(
                        question_id=new_qid.strip().upper(),
                        subject=new_subject.strip() or "General",
                        question=new_question_text.strip(),
                        maximum_marks=float(new_max_marks),
                        reference_answer=new_ref_answer.strip()
                    )
                    if ok:
                        if initial_concepts_str.strip():
                            for cpt in [c.strip() for c in initial_concepts_str.split(",") if c.strip()]:
                                add_rubric_concept(new_qid.strip().upper(), cpt, 1.0)
                        st.cache_data.clear()
                        st.success(f"Added Question {new_qid.strip().upper()} to the Question Bank!")
                        st.rerun()
                    else:
                        st.error("Failed to save question.")

    # Filter questions
    filtered_q = []
    for q in questions:
        if selected_subject != "All Subjects" and q.get("subject") != selected_subject:
            continue
        if search_query.strip():
            sq = search_query.strip().lower()
            blob = f"{q.get('question_id', '')} {q.get('subject', '')} {q.get('question', '')} {q.get('reference_answer', '')}".lower()
            if sq not in blob:
                continue
        filtered_q.append(q)

    st.markdown(f"**Displaying {len(filtered_q)} of {len(questions)} Faculty Questions**")

    if filtered_q:
        df_display = pd.DataFrame(filtered_q)[["question_id", "subject", "question", "maximum_marks", "reference_answer"]]
        df_display.columns = ["Question ID", "Subject", "Question", "Max Marks", "Reference Answer"]
        st.dataframe(df_display, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### Edit or Delete Existing Question")

    if not questions:
        st.info("No questions available to edit.")
        return

    q_labels = [f"{q['question_id']} — {q['question']} ({q['subject']})" for q in questions]
    selected_q_label = st.selectbox("Select Question to Edit or Delete:", options=q_labels)
    target_q = questions[q_labels.index(selected_q_label)]
    target_qid = target_q["question_id"]
    associated_rubrics = get_rubrics_for_question(target_qid)

    with st.form(f"edit_question_form_{target_qid}"):
        eq_c1, eq_c2, eq_c3 = st.columns([1.0, 1.5, 1.0])
        with eq_c1:
            st.text_input("Question ID", value=target_qid, disabled=True)
        with eq_c2:
            ed_subject = st.text_input("Subject", value=target_q.get("subject", ""))
        with eq_c3:
            ed_max_marks = st.number_input(
                "Maximum Marks",
                min_value=1.0,
                max_value=100.0,
                value=float(target_q.get("maximum_marks", 5.0)),
                step=1.0
            )

        ed_question = st.text_input("Question Text", value=target_q.get("question", ""))
        ed_ref = st.text_area("Faculty Reference Answer", value=target_q.get("reference_answer", ""), height=100)

        st.caption(f"Associated Rubric Concepts: {len(associated_rubrics)} items (Total Rubric Marks: {sum(float(r['marks']) for r in associated_rubrics):g})")

        save_q_btn = st.form_submit_button("Update Question Details", icon=":material/save:", width="stretch")
        if save_q_btn:
            ok = upsert_question(
                question_id=target_qid,
                subject=ed_subject,
                question=ed_question,
                maximum_marks=float(ed_max_marks),
                reference_answer=ed_ref
            )
            if ok:
                st.cache_data.clear()
                st.success(f"Updated Question {target_qid} successfully!")
                st.rerun()
            else:
                st.error(f"Failed to update Question {target_qid}.")

    # Delete with explicit confirmation checkbox and linked-evaluation check
    linked_eval_cnt = count_evaluations_for_question(target_qid)
    if linked_eval_cnt > 0:
        st.warning(
            f"Question {target_qid} is referenced by **{linked_eval_cnt}** existing evaluation record(s). "
            "Check the option below if you also want to delete those linked evaluation records."
        )

    del_c1, del_c2 = st.columns([2.2, 1.0])
    with del_c1:
        confirm_delete = st.checkbox(
            f"I confirm that I want to permanently delete Question {target_qid} and its associated rubric concepts.",
            key=f"confirm_del_{target_qid}"
        )
        cascade_delete = False
        if linked_eval_cnt > 0:
            cascade_delete = st.checkbox(
                f"Also delete the {linked_eval_cnt} linked evaluation record(s) for {target_qid}",
                key=f"cascade_del_{target_qid}"
            )
    with del_c2:
        if st.button(f"Delete Question {target_qid}", disabled=not confirm_delete, icon=":material/delete:", width="stretch"):
            if delete_question(target_qid, delete_linked_evaluations=cascade_delete):
                st.cache_data.clear()
                st.success(f"Deleted Question {target_qid}.")
                st.rerun()
            else:
                st.error(
                    f"Cannot delete Question {target_qid} because {linked_eval_cnt} evaluation record(s) still reference it. "
                    "Enable the cascade delete checkbox above if you want to remove them too."
                )
