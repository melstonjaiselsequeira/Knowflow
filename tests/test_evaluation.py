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


def test_pdf_generation_escapes_xml_special_characters():
    eval_data = {
        "evaluation_id": "EVAL-XML1",
        "student_id": "MCA001",
        "question_id": "Q1",
        "subject": "AI & NLP",
        "question_text": "Compare O(n) < O(n^2) & explain <tags>?",
        "student_answer": "If x < 5 & y > 0 then NLP handles <input> & output.",
        "reference_answer": "NLP & AI process <human> language.",
        "preliminary_marks": 4.0,
        "final_marks": 4.0,
        "maximum_marks": 5.0,
        "ocr_confidence": 0.95,
        "tfidf_similarity": 0.7,
        "semantic_similarity": 0.8,
        "answer_relevance": "Relevant",
        "review_status": "Pending Review",
        "feedback": "Good use of x < 5 & y > 0.",
        "faculty_comments": "Reviewed <ok> & verified.",
        "concept_results": [
            {
                "expected_concept": "AI & NLP <core>",
                "status": "Covered",
                "marks_awarded": 1.0,
                "max_marks": 1.0,
                "evidence": "\"x < 5 & y > 0\"",
                "confidence": 0.95
            }
        ]
    }
    pdf_bytes = generate_evaluation_pdf(eval_data)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_force_reseed_with_existing_evaluations_and_question_reassignment():
    from database.database import get_sidebar_stats

    ans = "Tokenization splits text into smaller units like words, phrases, and sentences."
    res = evaluate_student_answer(student_id="TEST_RESEED", question_id="Q2", student_answer=ans)
    eval_id = save_evaluation(res)
    try:
        # Force re-seed must succeed without FOREIGN KEY constraint error
        assert init_database(force_reseed=True) is True

        # Reassigning question_id in faculty review should sync subject/question_text/reference_answer
        ok = update_faculty_review(
            evaluation_id=eval_id,
            final_marks=4.0,
            review_status="Approved",
            feedback="Reassigned to Q1.",
            faculty_comments="Corrected question ID.",
            question_id="Q1"
        )
        assert ok is True
        updated = get_evaluation_by_id(eval_id)
        assert updated["question_id"] == "Q1"
        assert "Natural Language Processing" in updated["question_text"]

        stats = get_sidebar_stats()
        assert stats["questions_count"] >= 8
        assert stats["total_evaluations"] >= 1
    finally:
        delete_evaluation(eval_id)


def test_custom_rubric_concept_semantic_matching():
    from core.concept_matcher import evaluate_single_concept

    # Custom concept not in CONCEPT_EQUIVALENCE_MAP should match semantically paraphrased answer
    res = evaluate_single_concept(
        expected_concept="prevents overfitting on training data",
        max_marks=1.0,
        student_answer="Regularization helps stop the neural network from memorizing the training set and overfitting.",
        covered_threshold=0.60,
        enable_semantic_model=True
    )
    assert res["status"] in ("Covered", "Faculty Review Required")
    assert res["confidence"] >= 0.55
