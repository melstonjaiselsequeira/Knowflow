"""
Unit Tests for Image Processing, OCR Extraction, and Structured Answer Sheet Parsing.
Tests real functionality including:
- Image loading and metadata extraction
- OpenCV preprocessing pipeline
- Student ID extraction across format variations
- Question ID extraction across format variations
- Structured answer sheet parsing
- Live OCR extraction on sample answer images
"""
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ANSWER_IMAGES_DIR, ensure_dataset_available
from core.image_processing import load_image, rotate_image, crop_image_margins, preprocess_image_for_ocr
from core.text_extraction import extract_student_id, extract_question_id, parse_answer_sheet_text
from core.ocr_engine import perform_ocr_on_image


def test_student_id_extraction_variations():
    assert extract_student_id("Student ID: MCA001\nQuestion: Q1") == "MCA001"
    assert extract_student_id("ID: MCA002") == "MCA002"
    assert extract_student_id("Student: MCA003") == "MCA003"
    assert extract_student_id("Roll No: MCA015") == "MCA015"
    # OCR confusion fix: O instead of 0
    assert extract_student_id("Student ID: MCAO01") == "MCA001"
    assert extract_student_id("No student identifier here") is None


def test_question_id_extraction_variations():
    assert extract_question_id("Question: Q1") == "Q1"
    assert extract_question_id("Question 2: What is tokenization?") == "Q2"
    assert extract_question_id("Question No. 3") == "Q3"
    assert extract_question_id("Q4: What is CNN?") == "Q4"
    assert extract_question_id("Question Number: 8") == "Q8"
    assert extract_question_id("Random text without question number") is None


def test_parse_answer_sheet_text():
    raw_ocr = """
    MCA DEPARTMENT - STUDENT ANSWER SHEET
    Student ID: MCA001
    Question: Q1
    Question:
    What is Natural Language Processing?
    Student Answer:
    NLP is a branch of AI that helps computers understand and process human language.
    End of answer
    """
    parsed = parse_answer_sheet_text(raw_ocr)
    assert parsed["student_id"] == "MCA001"
    assert parsed["question_id"] == "Q1"
    assert "What is Natural Language Processing?" in parsed["question_text"]
    assert parsed["student_answer"] == "NLP is a branch of AI that helps computers understand and process human language."


def test_image_loading_and_preprocessing():
    ensure_dataset_available()
    sample_img = ANSWER_IMAGES_DIR / "MCA001_Q1.png"
    assert sample_img.exists(), "Sample image MCA001_Q1.png must exist"

    pil_img, meta = load_image(sample_img)
    assert meta["is_valid"] is True
    assert pil_img is not None
    assert meta["width"] > 100 and meta["height"] > 100

    rotated = rotate_image(pil_img, 90)
    assert rotated.size == (pil_img.size[1], pil_img.size[0])

    cropped = crop_image_margins(pil_img, top_pct=5.0, bottom_pct=5.0, left_pct=5.0, right_pct=5.0)
    assert cropped.size[0] < pil_img.size[0]

    preproc = preprocess_image_for_ocr(pil_img, apply_denoise=True, apply_clahe=True, apply_threshold=False)
    assert "processed_array" in preproc
    assert len(preproc["steps_applied"]) >= 2


def test_live_ocr_on_sample_image():
    ensure_dataset_available()
    sample_img = ANSWER_IMAGES_DIR / "MCA001_Q1.png"
    ocr_result = perform_ocr_on_image(sample_img)
    assert ocr_result["success"] is True
    assert ocr_result["student_id"] == "MCA001"
    assert ocr_result["question_id"] == "Q1"
    assert "language" in ocr_result["student_answer"].lower()
    assert ocr_result["ocr_confidence"] > 0.5
