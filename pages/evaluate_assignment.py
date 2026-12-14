"""
Page 2: Upload & Assignment Evaluation Workflow.
Implements all 10 required workflow steps:
1. Upload PNG, JPG, JPEG, WebP, or PDF (single or batch multiple uploads) OR select from dataset answer_images/
2. Display original image & image metadata (resolution, format, size)
3. Allow rotation (0°, 90°, 180°, 270°)
4. Allow cropping margins & OpenCV preprocessing controls (Noise reduction, CLAHE contrast, Adaptive Thresholding, Deskew)
5. Apply real OCR (EasyOCR CPU with bounding box overlay & confidence score)
6. Extract Student ID
7. Extract Question ID (with automatic fallback TF-IDF question identification if Question ID is absent)
8. Extract Question Text
9. Extract Student Answer Text
10. Allow faculty to manually verify/correct OCR output before grading, then run Rubric Evaluation & Faculty Review.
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
        subtitle="Upload Answer-Sheet Images → Computer Vision Preprocessing → OCR Extraction → Rubric Grading & Faculty Review",
        badge_text="Step-by-Step OCR & NLP Pipeline"
    )

    questions_bank = get_all_questions()
    if not questions_bank:
        st.error("No questions found in the Question Bank. Please add questions first.")
        return

    q_map = {q["question_id"]: q for q in questions_bank}
    q_options = [f"{q['question_id']} — {q['question']} ({q['subject']})" for q in questions_bank]
    q_id_list = [q["question_id"] for q in questions_bank]

    # Source selection: Upload files, pick from local dataset images, OR direct text entry
    st.markdown('<div class="saas-card">', unsafe_allow_html=True)
    st.markdown('<div class="saas-card-header"><span>Step 1: Select Input Source (Answer-Sheet Images or Direct Text)</span></div>', unsafe_allow_html=True)

    source_mode = st.radio(
        "Input Source",
        options=[
            "Upload Answer-Sheet Image(s) (PNG, JPG, JPEG, WebP, PDF)",
            "Select from Hackathon Dataset Answer Images (answer_images/)",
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
            "Upload one or more student answer sheet images (supports batch evaluation)",
            type=["png", "jpg", "jpeg", "webp", "pdf"],
            accept_multiple_files=True
        )
        if uploaded_files:
            selected_sources = list(uploaded_files)
    else:
        sample_paths = list_sample_answer_images()
        sample_names = [p.name for p in sample_paths]
        chosen_names = st.multiselect(
            "Choose one or more answer-sheet images from data/answer_images/ (OCR will run directly on the image files):",
            options=sample_names,
            default=[sample_names[0]] if sample_names else []
        )
        name_to_path = {p.name: p for p in sample_paths}
        selected_sources = [name_to_path[n] for n in chosen_names if n in name_to_path]

    st.markdown('</div>', unsafe_allow_html=True)

    if not selected_sources:
        st.info("Please upload at least one answer-sheet image or select a sample image above to begin OCR and evaluation.")
        return

    # Image Preprocessing & Orientation Controls
    with st.expander("Step 2: Image Orientation, Cropping & OpenCV Preprocessing Settings", expanded=False, icon=":material/tune:"):
        pp_c1, pp_c2, pp_c3 = st.columns(3)
        with pp_c1:
            rotation_angle = st.selectbox("Rotate Image (Clockwise)", options=[0, 90, 180, 270], index=0)
            apply_denoise = st.checkbox("Noise Reduction (Bilateral Filter)", value=True)
            apply_clahe = st.checkbox("Contrast Enhancement (CLAHE)", value=True)
        with pp_c2:
            apply_threshold = st.checkbox("Adaptive Gaussian Thresholding", value=False)
            apply_deskew = st.checkbox("Automatic Document Deskewing", value=False)
        with pp_c3:
            st.caption("Crop Margins (% from edges)")
            cr_top = st.slider("Top / Bottom Margin %", 0.0, 25.0, 0.0, 1.0)
            cr_side = st.slider("Left / Right Margin %", 0.0, 25.0, 0.0, 1.0)

    crop_margins = {"top": cr_top, "bottom": cr_top, "left": cr_side, "right": cr_side}

    # Batch or Single OCR Execution Button
    btn_col1, btn_col2 = st.columns([1.6, 2.4])
    with btn_col1:
        run_ocr_clicked = st.button(
            f"Step 3: Run OCR & Extract Text ({len(selected_sources)} image{'s' if len(selected_sources) > 1 else ''})",
            type="primary",
            icon=":material/document_scanner:",
            width="stretch"
        )
    with btn_col2:
        if len(selected_sources) > 1:
            batch_auto_grade = st.button(
                f"Batch OCR + Auto-Evaluate All {len(selected_sources)} Uploaded Images",
                icon=":material/bolt:",
                width="stretch"
            )
        else:
            batch_auto_grade = False

    if "ocr_cache_results" not in st.session_state:
        st.session_state["ocr_cache_results"] = {}
    if "graded_results" not in st.session_state:
        st.session_state["graded_results"] = {}
    if "ocr_run_version" not in st.session_state:
        st.session_state["ocr_run_version"] = 0

    if run_ocr_clicked or batch_auto_grade:
        st.session_state["ocr_cache_results"] = {}
        st.session_state["ocr_run_version"] += 1
        prog = st.progress(0.0, text="Running Computer Vision & OCR extraction...")
        for idx, src in enumerate(selected_sources):
            src_name = getattr(src, "name", str(src))
            prog.progress((idx + 1) / len(selected_sources), text=f"Running OCR on {src_name}...")
            ocr_res = run_image_ocr_pipeline(
                image_source=src,
                rotation_angle=rotation_angle,
                crop_margins=crop_margins,
                apply_denoise=apply_denoise,
                apply_clahe=apply_clahe,
                apply_threshold=apply_threshold,
                apply_deskew=apply_deskew
            )
            st.session_state["ocr_cache_results"][src_name] = ocr_res

            if batch_auto_grade and ocr_res.get("success"):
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

    # Auto-run OCR on first selected image if not yet in cache
    for src in selected_sources:
        src_name = getattr(src, "name", str(src))
        if src_name not in st.session_state["ocr_cache_results"]:
            with st.spinner(f"Extracting OCR from {src_name}..."):
                ocr_res = run_image_ocr_pipeline(
                    image_source=src,
                    rotation_angle=rotation_angle,
                    crop_margins=crop_margins,
                    apply_denoise=apply_denoise,
                    apply_clahe=apply_clahe,
                    apply_threshold=apply_threshold,
                    apply_deskew=apply_deskew
                )
                st.session_state["ocr_cache_results"][src_name] = ocr_res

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

            # Display Image Views & Metadata
            img_c1, img_c2 = st.columns([1.25, 1.75])
            with img_c1:
                view_choice = st.radio(
                    "Image View Mode",
                    options=["Annotated OCR Bounding Boxes", "Original Uploaded Image", "OpenCV Preprocessed Image"],
                    horizontal=True,
                    key=f"view_mode_{idx}_{src_name}"
                )
                if view_choice == "Original Uploaded Image" and ocr_res.get("original_image"):
                    st.image(ocr_res["original_image"], caption=f"Original: {meta.get('filename')}", width="stretch")
                elif view_choice == "OpenCV Preprocessed Image" and ocr_res.get("processed_image"):
                    st.image(ocr_res["processed_image"], caption="Preprocessed for OCR", width="stretch")
                elif ocr_res.get("annotated_image"):
                    st.image(ocr_res["annotated_image"], caption="OCR Bounding Boxes & Confidence", width="stretch")

                st.markdown(
                    f"""
                    <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:0.6rem 0.85rem; font-size:0.8rem; color:#334155;">
                        <b>Image Metadata:</b> {meta.get('width')}×{meta.get('height')} px |
                        Format: <b>{meta.get('format')}</b> | Size: <b>{meta.get('size_kb')} KB</b> |
                        OCR Engine: <b>{ocr_res.get('ocr_engine_used', 'EasyOCR')}</b> |
                        Confidence: <b>{float(ocr_res.get('ocr_confidence', 0))*100:.1f}%</b>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with img_c2:
                st.markdown("#### Step 4: Verify & Edit OCR-Extracted Fields Before Grading")

                # Display any OCR confidence or extraction warnings prominently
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

                ocr_ver = st.session_state.get("ocr_run_version", 0)
                f_c1, f_c2 = st.columns([1, 1.8])
                with f_c1:
                    verified_sid = st.text_input(
                        "Extracted Student ID (Editable)",
                        value=ocr_res.get("student_id") or "",
                        placeholder="e.g., MCA001",
                        key=f"sid_input_{idx}_{src_name}_v{ocr_ver}"
                    )
                with f_c2:
                    selected_q_label = st.selectbox(
                        "Identified Faculty Question (Editable)",
                        options=q_options,
                        index=default_q_idx,
                        key=f"qid_select_{idx}_{src_name}_v{ocr_ver}"
                    )
                    verified_qid = q_id_list[q_options.index(selected_q_label)]

                active_q_record = q_map[verified_qid]

                st.text_input(
                    "OCR-Extracted Question Text from Sheet",
                    value=ocr_res.get("question_text", ""),
                    key=f"qtext_ocr_{idx}_{src_name}_v{ocr_ver}"
                )

                verified_answer = st.text_area(
                    "OCR-Extracted Student Answer (Faculty may correct OCR typos before evaluation)",
                    value=ocr_res.get("student_answer", ""),
                    height=100,
                    key=f"ans_input_{idx}_{src_name}_v{ocr_ver}"
                )

                with st.expander("View Raw Unparsed OCR Output & Reference Answer"):
                    st.markdown("**Raw OCR Lines:**")
                    st.code(ocr_res.get("raw_text", ""), language="text")
                    st.markdown(f"**Reference Answer for {verified_qid} ({active_q_record['subject']}):**")
                    st.info(active_q_record["reference_answer"])

                grade_btn = st.button(
                    f"Step 5: Evaluate Answer with Rubric Engine ({verified_qid})",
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
                        with st.spinner("Running NLP preprocessing, semantic comparison, rubric concept matching & feedback generation..."):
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

            # Display Explainable Evaluation Report if graded
            if src_name in st.session_state["graded_results"]:
                st.markdown("---")
                st.markdown("### Step 6: Explainable Evaluation Report & Faculty Supervision")
                render_evaluation_report_card(
                    eval_data=st.session_state["graded_results"][src_name],
                    original_image=ocr_res.get("original_image"),
                    annotated_image=ocr_res.get("annotated_image"),
                    key_prefix=f"eval_rep_{idx}_{src_name}",
                    allow_faculty_edit=True
                )
