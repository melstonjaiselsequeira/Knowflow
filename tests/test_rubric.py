"""
Unit Tests for Database Loading, Question Retrieval, Rubric Retrieval, and Concept Matching.
Tests real functionality including:
- CSV loading and database seeding
- Question retrieval and fallback TF-IDF matching
- Rubric concept retrieval
- Semantic equivalence matching ("AI" -> "Artificial Intelligence", "labelled training examples" -> "labelled data",
  "new inputs" -> "unseen inputs", "removing noise" -> "noise removal", "splitting text" -> "tokenization",
  "emotions" -> "emotions")
- Negation preservation ("not", "never") preventing false concept matches
"""
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import init_database, get_all_questions, get_question_by_id, get_rubrics_for_question
from core.question_identifier import identify_question
from core.text_preprocessing import preprocess_student_answer
from core.concept_matcher import evaluate_single_concept


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    init_database()


def test_questions_and_rubrics_loaded():
    questions = get_all_questions()
    assert len(questions) >= 8

    q1 = get_question_by_id("Q1")
    assert q1 is not None
    assert q1["subject"] == "NLP"
    assert float(q1["maximum_marks"]) == 5.0

    r1 = get_rubrics_for_question("Q1")
    assert len(r1) == 5
    assert sum(float(r["marks"]) for r in r1) == 5.0


def test_fallback_question_identification():
    # Missing Question ID, only Question Text provided
    res = identify_question(
        extracted_question_id=None,
        extracted_question_text="What is a Convolutional Neural Network (CNN)?"
    )
    assert res["matched"] is True
    assert res["question_record"]["question_id"] == "Q4"
    assert res["confidence"] > 0.5


def test_nlp_preprocessing_preserves_negations_and_technical_terms():
    prep = preprocess_student_answer("NLP is not a branch of AI and never helps computers understand language.")
    assert "not" in prep["filtered_tokens"]
    assert "never" in prep["filtered_tokens"]
    assert "ai" in prep["filtered_tokens"]
    assert "nlp" in prep["filtered_tokens"]


def test_required_semantic_concept_equivalences():
    # 1. "AI" matches "Artificial Intelligence / AI"
    c1 = evaluate_single_concept("Artificial Intelligence / AI", 1.0, "NLP is a branch of AI.")
    assert c1["status"] == "Covered" and c1["marks_awarded"] == 1.0

    # 2. "labelled training examples" matches "labelled data"
    c2 = evaluate_single_concept("labelled data", 1.0, "The model learns from labelled training examples.")
    assert c2["status"] == "Covered" and c2["marks_awarded"] == 1.0

    # 3. "new inputs" matches "unseen / new inputs"
    c3 = evaluate_single_concept("unseen / new inputs", 1.0, "It predicts outputs for new inputs.")
    assert c3["status"] == "Covered" and c3["marks_awarded"] == 1.0

    # 4. "removing noise" matches "noise removal"
    c4 = evaluate_single_concept("noise removal", 1.0, "Image preprocessing includes removing noise and filtering.")
    assert c4["status"] == "Covered" and c4["marks_awarded"] == 1.0

    # 5. "divides text" matches "splitting text"
    c5 = evaluate_single_concept("splitting text", 1.0, "Tokenization divides text into smaller units.")
    assert c5["status"] == "Covered" and c5["marks_awarded"] == 1.0

    # 6. "emotions" matches "emotions"
    c6 = evaluate_single_concept("emotions", 1.0, "It identifies opinions and emotions expressed in text.")
    assert c6["status"] == "Covered" and c6["marks_awarded"] == 1.0


def test_negated_concept_is_not_awarded_marks():
    c_neg = evaluate_single_concept("computers", 1.0, "This does not involve computers at all.")
    assert c_neg["status"] == "Missing"
    assert c_neg["marks_awarded"] == 0.0
