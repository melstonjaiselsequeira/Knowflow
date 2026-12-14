"""
Page 2: Upload & Assignment Evaluation Workflow.
Streamlined 3-step automated workflow:
1. Upload PNG, JPG, JPEG, WebP, or PDF (single or batch), pick a sample image, or type an answer directly.
2. Automatic OpenCV preprocessing, OCR extraction, and Question Identification run immediately;
   faculty can optionally verify or edit the extracted fields.
3. Run Rubric Evaluation & Faculty Review.
"""
from typing import Dict, Any, List
import streamlit as st

from database.database import get_all_questions
from services.dataset_service import list_sample_answer_images
from services.evaluation_service import run_image_ocr_pipeline, run_grading_pipeline
from components.metrics import render_hero_banner
from components.evaluation_card import render_evaluation_report_card


def render_evaluate_assignment_page() -> None:
    render_hero_banner(
        title="Evaluate Student Assignment",
        subtitle="Upload Answer-Sheet Images → Automatic OCR & Question Matching → Rubric Grading & Faculty Review"
    )

    questions_bank = get_all_questions()
    if not questions_bank:
        st.error("No questions found in the Question Bank. Please add questions first.")
        return

    q_map = {q["question_id"]: q for q in questions_bank}
    q_options = [f"{q['question_id']} — {q['question']} ({q['subject']})" for q in questions_bank]
    q_id_list = [q["question_id"] for q in questions_bank]

    # Step 1: Source selection
    st.markdown('<div class="saas-card">', unsafe_allow_html=True)
    st.markdown('<div class="saas-card-header"><span>Step 1: Select Input Source (Answer-Sheet Images or Direct Text)</span></div>', unsafe_allow_html=True)

    source_mode = st.radio(
        "Input Source",
        options=[
            "Upload Answer-Sheet Image(s) (PNG, JPG, JPEG, WebP, PDF)",
            "Select from Dataset Answer Images (answer_images/)",
            "Direct Text Entry (Quick Rubric Evaluation)"
        ],
        horizontal=True
    )

    if source_mode.startswith("Direct Text"):
        st.markdown('</div>', unsafe_allow_html=True)
        with st.form("direct_text_eval_form"):
            dt_c1, dt_c2 = st.columns([1.0, 2.0])
            with dt_c1:
                dt_sid = st.text_input("Student ID", value="MCA001", placeholder="e.g., MCA001")
            with dt_c2:
                dt_q_label = st.selectbox("Select Question", options=q_options)
                dt_qid = q_id_list[q_options.index(dt_q_label)]
            dt_answer = st.text_area(
                "Student Answer Text",
                placeholder="Paste or type the student's answer here for immediate rubric evaluation...",
                height=120
            )
            dt_submit = st.form_submit_button("Evaluate Typed Answer with Rubric Engine", type="primary", icon=":material/play_arrow:", width="stretch")

        if dt_submit:
            if not dt_sid.strip():
                st.error("Please enter a Student ID.")
            elif not dt_answer.strip():
                st.error("Please enter the student's answer text.")
            else:
                with st.spinner("Running NLP preprocessing, semantic comparison, rubric matching & feedback generation..."):
                    eval_out = run_grading_pipeline(
                        student_id=dt_sid.strip(),
                        question_id=dt_qid,
                        student_answer=dt_answer.strip(),
                        ocr_confidence=1.0,
                        ocr_raw_text=dt_answer.strip(),
                        image_filename="direct_text_entry.txt",
                        auto_save=True
                    )
                    st.session_state["direct_text_eval_result"] = eval_out
                st.success(f"Evaluation completed and saved (ID: {eval_out.get('evaluation_id')})!")

        if "direct_text_eval_result" in st.session_state:
            st.markdown("---")
            st.markdown("### Explainable Evaluation Report & Faculty Supervision")
            render_evaluation_report_card(
                eval_data=st.session_state["direct_text_eval_result"],
                key_prefix="direct_text_eval",
                allow_faculty_edit=True
            )
        return

    selected_sources: List[Any] = []
    if source_mode.startswith("Upload"):
        uploaded_files = st.file_uploader(
            "Upload one or more student answer sheet images (OCR & preprocessing run automatically)",
            type=["png", "jpg", "jpeg", "webp", "pdf"],
            accept_multiple_files=True
        )
        if uploaded_files:
            selected_sources = list(uploaded_files)
    else:
        sample_paths = list_sample_answer_images()
        sample_names = [p.name for p in sample_paths]
        chosen_names = st.multiselect(
            "Choose one or more answer-sheet images from data/answer_images/ (OCR runs automatically):",
            options=sample_names,
            default=[sample_names[0]] if sample_names else []
        )
        name_to_path = {p.name: p for p in sample_paths}
        selected_sources = [name_to_path[n] for n in chosen_names if n in name_to_path]

    st.markdown('</div>', unsafe_allow_html=True)

    if not selected_sources:
        st.info("Upload an answer-sheet image or select a sample image above — preprocessing and OCR extraction will run automatically.")
        return

    if "ocr_cache_results" not in st.session_state:
        st.session_state["ocr_cache_results"] = {}
    if "graded_results" not in st.session_state:
        st.session_state["graded_results"] = {}

    # Automatic OCR & OpenCV preprocessing for any newly uploaded/selected image
    for src in selected_sources:
        src_name = getattr(src, "name", str(src))
        if src_name not in st.session_state["ocr_cache_results"]:
            with st.spinner(f"Automatically preprocessing & extracting text from {src_name}..."):
                ocr_res = run_image_ocr_pipeline(
                    image_source=src,
                    apply_denoise=True,
                    apply_clahe=True,
                    apply_threshold=False,
                    apply_deskew=False
                )
                st.session_state["ocr_cache_results"][src_name] = ocr_res

    # Optional 1-click batch auto-evaluate when multiple images are selected
    if len(selected_sources) > 1:
        if st.button(
            f"Auto-Evaluate All {len(selected_sources)} Uploaded Images",
            type="primary",
            icon=":material/bolt:",
            width="stretch"
        ):
            prog = st.progress(0.0, text="Evaluating all uploaded answer sheets...")
            for idx, src in enumerate(selected_sources):
                src_name = getattr(src, "name", str(src))
                prog.progress((idx + 1) / len(selected_sources), text=f"Evaluating {src_name}...")
                ocr_res = st.session_state["ocr_cache_results"].get(src_name, {})
                if ocr_res.get("success"):
                    q_ident = ocr_res.get("question_identification", {})
                    matched_q = q_ident.get("question_record")
                    qid_to_use = matched_q["question_id"] if matched_q else (ocr_res.get("question_id") or q_id_list[0])
                    sid_to_use = ocr_res.get("student_id") or "UNKNOWN"
                    ans_to_use = ocr_res.get("student_answer", "")
                    if ans_to_use.strip():
                        eval_out = run_grading_pipeline(
                            student_id=sid_to_use,
                            question_id=qid_to_use,
                            student_answer=ans_to_use,
                            ocr_confidence=float(ocr_res.get("ocr_confidence", 0.0)),
                            ocr_raw_text=ocr_res.get("raw_text", ""),
                            image_filename=ocr_res.get("metadata", {}).get("filename", src_name),
                            auto_save=True
                        )
                        st.session_state["graded_results"][src_name] = eval_out
            prog.empty()
            st.success(f"Completed batch evaluation for {len(selected_sources)} images!")

    # Render tabs for each uploaded image
    tab_titles = [getattr(s, "name", str(s)) for s in selected_sources]
    tabs = st.tabs(tab_titles)

    for idx, (src, tab) in enumerate(zip(selected_sources, tabs)):
        src_name = getattr(src, "name", str(src))
        ocr_res = st.session_state["ocr_cache_results"].get(src_name, {})

        with tab:
            meta = ocr_res.get("metadata", {})
            if not meta.get("is_valid", False):
                st.error(f"Image Error: {ocr_res.get('error', 'Unsupported or corrupted file.')}")
                continue

            # Step 2: Side-by-side Image Preview & Automatically Extracted Fields
            img_c1, img_c2 = st.columns([1.25, 1.75])
            with img_c1:
                view_choice = st.radio(
                    "Image Preview",
                    options=["Annotated OCR Boxes", "Original Image"],
                    horizontal=True,
                    key=f"view_mode_{idx}_{src_name}"
                )
                if view_choice == "Original Image" and ocr_res.get("original_image"):
                    st.image(ocr_res["original_image"], caption=f"Original: {meta.get('filename')}", width="stretch")
                elif ocr_res.get("annotated_image"):
                    st.image(ocr_res["annotated_image"], caption="Detected OCR Regions & Confidence", width="stretch")

                st.markdown(
                    f"""
                    <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:0.6rem 0.85rem; font-size:0.8rem; color:#334155;">
                        <b>Image:</b> {meta.get('width')}×{meta.get('height')} px ({meta.get('format')}, {meta.get('size_kb')} KB) |
                        <b>OCR Engine:</b> {ocr_res.get('ocr_engine_used', 'Auto')} |
                        <b>Confidence:</b> {float(ocr_res.get('ocr_confidence', 0))*100:.1f}%
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with img_c2:
                st.markdown("#### Step 2: Review Extracted Fields & Evaluate")

                for w in ocr_res.get("warnings", []):
                    st.warning(w)

                q_ident = ocr_res.get("question_identification", {})
                if q_ident.get("message"):
                    if q_ident.get("requires_faculty_confirmation"):
                        st.warning(f"**Question Identification Notice:** {q_ident['message']}")
                    else:
                        st.info(f"**Question Identified:** {q_ident['message']}")

                matched_q = q_ident.get("question_record")
                default_qid = matched_q["question_id"] if matched_q else (ocr_res.get("question_id") or q_id_list[0])
                default_q_idx = q_id_list.index(default_qid) if default_qid in q_id_list else 0

                f_c1, f_c2 = st.columns([1, 1.8])
                with f_c1:
                    verified_sid = st.text_input(
                        "Student ID (Editable)",
                        value=ocr_res.get("student_id") or "",
                        placeholder="e.g., MCA001",
                        key=f"sid_input_{idx}_{src_name}"
                    )
                with f_c2:
                    selected_q_label = st.selectbox(
                        "Identified Question (Editable)",
                        options=q_options,
                        index=default_q_idx,
                        key=f"qid_select_{idx}_{src_name}"
                    )
                    verified_qid = q_id_list[q_options.index(selected_q_label)]

                active_q_record = q_map[verified_qid]

                verified_answer = st.text_area(
                    "Extracted Student Answer (Editable if OCR needs minor fixes)",
                    value=ocr_res.get("student_answer", ""),
                    height=110,
                    key=f"ans_input_{idx}_{src_name}"
                )

                with st.expander("View Raw OCR Text & Reference Answer"):
                    st.markdown("**Raw OCR Lines:**")
                    st.code(ocr_res.get("raw_text", ""), language="text")
                    st.markdown(f"**Reference Answer for {verified_qid} ({active_q_record['subject']}):**")
                    st.info(active_q_record["reference_answer"])

                grade_btn = st.button(
                    f"Evaluate Answer ({verified_qid})",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                    key=f"grade_btn_{idx}_{src_name}"
                )

                if grade_btn:
                    if not verified_sid.strip():
                        st.error("Student ID is missing. Please enter or confirm the Student ID before grading.")
                    elif not verified_answer.strip():
                        st.error("Student Answer text is empty. Please verify OCR output or enter the extracted text.")
                    else:
                        with st.spinner("Running NLP preprocessing, rubric concept matching & feedback generation..."):
                            eval_out = run_grading_pipeline(
                                student_id=verified_sid.strip(),
                                question_id=verified_qid,
                                student_answer=verified_answer.strip(),
                                ocr_confidence=float(ocr_res.get("ocr_confidence", 0.0)),
                                ocr_raw_text=ocr_res.get("raw_text", ""),
                                image_filename=meta.get("filename", src_name),
                                auto_save=True
                            )
                            st.session_state["graded_results"][src_name] = eval_out
                        st.success(f"Evaluation completed and saved (ID: {eval_out.get('evaluation_id')})!")

            # Step 3: Explainable Evaluation Report if graded
            if src_name in st.session_state["graded_results"]:
                st.markdown("---")
                st.markdown("### Step 3: Explainable Evaluation Report & Faculty Supervision")
                render_evaluation_report_card(
                    eval_data=st.session_state["graded_results"][src_name],
                    original_image=ocr_res.get("original_image"),
                    annotated_image=ocr_res.get("annotated_image"),
                    key_prefix=f"eval_rep_{idx}_{src_name}",
                    allow_faculty_edit=True
                )
