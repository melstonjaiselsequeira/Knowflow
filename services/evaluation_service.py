"""
Evaluation Service Layer.
Integrates Streamlit resource caching (@st.cache_resource) for OCR and Semantic Models
with the core OCR, question identification, rubric evaluation, and database persistence modules.
"""
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import io
from PIL import Image
import streamlit as st

from database.database import (
    get_all_questions,
    get_question_by_id,
    get_rubrics_for_question,
    save_evaluation,
    update_faculty_review,
    get_settings
)
from core.ocr_engine import (
    get_easyocr_reader,
    perform_ocr_on_image
)
from core.semantic_similarity import get_semantic_model
from core.question_identifier import identify_question
from core.evaluation_engine import evaluate_student_answer


@st.cache_resource(show_spinner=False)
def load_cached_ocr_reader():
    """Caches the EasyOCR Reader across Streamlit reruns so it loads only once."""
    return get_easyocr_reader()


@st.cache_resource(show_spinner=False)
def load_cached_semantic_model(model_name: str = "all-MiniLM-L6-v2", enable_model: bool = True):
    """Caches the SentenceTransformer model across Streamlit reruns so it loads only once."""
    return get_semantic_model(model_name=model_name, enable_model=enable_model)


def run_image_ocr_pipeline(
    image_source: Union[str, Path, bytes, io.BytesIO, Image.Image],
    rotation_angle: int = 0,
    crop_margins: Optional[Dict[str, float]] = None,
    apply_denoise: bool = True,
    apply_clahe: bool = True,
    apply_threshold: bool = False,
    apply_deskew: bool = False
) -> Dict[str, Any]:
    """
    Runs the cached OCR pipeline on an uploaded image and performs initial question identification.
    """
    settings = get_settings()
    engine_pref = str(settings.get("ocr_engine_preference", "auto")).lower()
    # Warm up cached EasyOCR reader only when EasyOCR is selected or auto
    if engine_pref in ("auto", "easyocr"):
        load_cached_ocr_reader()

    ocr_result = perform_ocr_on_image(
        image_source=image_source,
        rotation_angle=rotation_angle,
        crop_margins=crop_margins,
        apply_denoise=apply_denoise,
        apply_clahe=apply_clahe,
        apply_threshold=apply_threshold,
        apply_deskew=apply_deskew,
        confidence_warning_threshold=float(settings.get("ocr_confidence_warning_threshold", 0.75)),
        engine_preference=engine_pref
    )

    questions_bank = get_all_questions()
    q_match = identify_question(
        extracted_question_id=ocr_result.get("question_id"),
        extracted_question_text=ocr_result.get("question_text", ""),
        extracted_answer_text=ocr_result.get("student_answer", ""),
        questions_bank=questions_bank,
        match_threshold=float(settings.get("question_match_threshold", 0.35))
    )

    ocr_result["question_identification"] = q_match
    return ocr_result


def run_grading_pipeline(
    student_id: str,
    question_id: str,
    student_answer: str,
    ocr_confidence: float = 1.0,
    ocr_raw_text: str = "",
    image_filename: str = "uploaded_image.png",
    auto_save: bool = True
) -> Dict[str, Any]:
    """
    Executes the full NLP + Rubric Evaluation pipeline on the OCR-extracted (or faculty-verified) text
    and saves the preliminary evaluation to SQLite.
    """
    settings = get_settings()
    if settings.get("enable_semantic_model", True):
        load_cached_semantic_model(
            model_name=str(settings.get("semantic_model_name", "all-MiniLM-L6-v2")),
            enable_model=True
        )

    question_rec = get_question_by_id(question_id)
    if not question_rec:
        raise ValueError(f"Question '{question_id}' does not exist in the Question Bank.")

    rubrics = get_rubrics_for_question(question_id)
    if not rubrics:
        raise ValueError(f"No rubric concepts found for Question '{question_id}'.")

    eval_result = evaluate_student_answer(
        student_id=student_id,
        question_id=question_id,
        student_answer=student_answer,
        question_record=question_rec,
        rubric_items=rubrics,
        ocr_confidence=ocr_confidence,
        ocr_raw_text=ocr_raw_text,
        image_filename=image_filename,
        settings=settings
    )

    if auto_save:
        eval_id = save_evaluation(eval_result)
        eval_result["evaluation_id"] = eval_id

    return eval_result
