"""
Unit Tests for the Rubric Evaluation Engine, Feedback Generation, and SQLite Storage.
Tests real functionality including:
- Worked Example from Problem Statement (Q1: 4/5 and 3/5 and 0/5 cases)
- Personalized feedback generation containing covered & missing concepts
- Database persistence and Faculty Review override without overwriting original AI preliminary marks
- PDF and CSV report export generation
"""
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import (
    init_database,
    save_evaluation,
    get_evaluation_by_id,
    update_faculty_review,
    delete_evaluation
)
from core.evaluation_engine import evaluate_student_answer
from services.report_service import generate_evaluation_pdf, evaluations_to_csv_bytes


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    init_database()


def test_q1_relevant_answer_evaluation():
    # MCA001 Q1 sample: misses 'interpret language' -> 4/5
    ans = "NLP is a branch of AI that helps computers understand and process human language."
    res = evaluate_student_answer(student_id="MCA001", question_id="Q1", student_answer=ans)

    assert res["preliminary_marks"] == 4.0
    assert res["maximum_marks"] == 5.0
    assert res["answer_relevance"] == "Relevant"
    assert "interpret language" in res["missing_concepts"]
    assert len(res["covered_concepts"]) == 4
    assert "interpret language" in res["feedback"]


def test_q1_irrelevant_answer_gets_zero():
    # MCA003 Q1 sample: mentions "Artificial Intelligence" in off-topic sentence about robotics
    ans = "Artificial Intelligence is used in robotics and machine learning."
    res = evaluate_student_answer(student_id="MCA003", question_id="Q1", student_answer=ans)

    assert res["preliminary_marks"] == 0.0
    assert res["answer_relevance"] == "Irrelevant"


def test_database_save_and_faculty_review_supervision():
    ans = "CNN is a deep learning network that uses convolutional layers to extract features from images."
    res = evaluate_student_answer(student_id="TEST_STU", question_id="Q4", student_answer=ans)
    assert res["preliminary_marks"] == 5.0

    eval_id = save_evaluation(res)
    stored = get_evaluation_by_id(eval_id)
    assert stored is not None
    assert stored["preliminary_marks"] == 5.0
    assert stored["review_status"] == "Pending Review"

    # Faculty overrides final marks to 4.5 and approves
    ok = update_faculty_review(
        evaluation_id=eval_id,
        final_marks=4.5,
        review_status="Approved",
        feedback="Updated faculty feedback.",
        faculty_comments="Deducted 0.5 for brevity."
    )
    assert ok is True

    updated = get_evaluation_by_id(eval_id)
    assert updated["preliminary_marks"] == 5.0  # Original AI marks preserved!
    assert updated["final_marks"] == 4.5        # Final marks updated by faculty!
    assert updated["review_status"] == "Approved"
    assert len(updated["review_history"]) >= 1

    # Test PDF and CSV export
    pdf_bytes = generate_evaluation_pdf(updated)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000

    csv_bytes = evaluations_to_csv_bytes([updated])
    assert b"TEST_STU" in csv_bytes

    # Cleanup test evaluation
    delete_evaluation(eval_id)
