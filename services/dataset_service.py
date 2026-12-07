"""
Dataset Management Service.
Handles loading and caching of dataset files (questions.csv, marking_rubric.csv, student_answers.csv, answer_images/).
Strictly isolates validation benchmark columns from grading inputs.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import streamlit as st

from config import (
    DATA_DIR,
    QUESTIONS_CSV,
    RUBRIC_CSV,
    STUDENT_ANSWERS_CSV,
    ANSWER_IMAGES_DIR,
    ensure_dataset_available,
    logger
)


@st.cache_data(ttl=60, show_spinner=False)
def load_questions_dataframe() -> pd.DataFrame:
    """Loads questions.csv into a Pandas DataFrame."""
    ensure_dataset_available()
    if QUESTIONS_CSV.exists():
        return pd.read_csv(QUESTIONS_CSV)
    return pd.DataFrame(columns=["question_id", "subject", "question", "maximum_marks", "reference_answer"])


@st.cache_data(ttl=60, show_spinner=False)
def load_rubrics_dataframe() -> pd.DataFrame:
    """Loads marking_rubric.csv into a Pandas DataFrame."""
    ensure_dataset_available()
    if RUBRIC_CSV.exists():
        return pd.read_csv(RUBRIC_CSV)
    return pd.DataFrame(columns=["question_id", "concept_or_expected_point", "marks"])


@st.cache_data(ttl=60, show_spinner=False)
def load_benchmark_validation_dataframe() -> pd.DataFrame:
    """
    Loads student_answers.csv ONLY for the Dataset Testing / Benchmark Validation workflow.
    MUST NEVER be used as input to the evaluation service.
    """
    ensure_dataset_available()
    if STUDENT_ANSWERS_CSV.exists():
        return pd.read_csv(STUDENT_ANSWERS_CSV)
    return pd.DataFrame(columns=[
        "student_id", "question_id", "answer_image",
        "student_answer_text_for_validation_only",
        "expected_marks_out_of_5", "expected_category"
    ])


def list_sample_answer_images() -> List[Path]:
    """Returns sorted list of sample answer sheet image paths in data/answer_images/."""
    ensure_dataset_available()
    if not ANSWER_IMAGES_DIR.exists():
        return []
    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        images.extend(ANSWER_IMAGES_DIR.glob(ext))
    return sorted(images, key=lambda p: p.name)


@st.cache_data(ttl=60, show_spinner=False)
def get_dataset_health_status() -> Dict[str, Any]:
    """Checks presence and record counts of all dataset components."""
    ok = ensure_dataset_available()
    q_exists = QUESTIONS_CSV.exists()
    r_exists = RUBRIC_CSV.exists()
    s_exists = STUDENT_ANSWERS_CSV.exists()
    imgs = list_sample_answer_images()

    q_count = len(pd.read_csv(QUESTIONS_CSV)) if q_exists else 0
    r_count = len(pd.read_csv(RUBRIC_CSV)) if r_exists else 0
    s_count = len(pd.read_csv(STUDENT_ANSWERS_CSV)) if s_exists else 0

    return {
        "is_healthy": ok and q_exists and r_exists and len(imgs) > 0,
        "questions_csv_present": q_exists,
        "questions_count": q_count,
        "rubric_csv_present": r_exists,
        "rubric_concepts_count": r_count,
        "benchmark_csv_present": s_exists,
        "benchmark_samples_count": s_count,
        "sample_images_count": len(imgs),
        "data_directory": str(DATA_DIR)
    }
