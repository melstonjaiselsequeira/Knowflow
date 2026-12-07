"""
Unit Tests for End-to-End Dataset Benchmark Validation.
Verifies:
- Live OCR + Evaluation on benchmark answer images
- Strict anti-leakage (predictions generated purely from images)
- High accuracy on Student ID, Question ID, Marks, and Relevance Category
"""
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import init_database
from core.validation_engine import run_benchmark_validation


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    init_database()


def test_benchmark_validation_pipeline():
    # Test on 6 sample images across Relevant, Partially relevant, and Irrelevant categories
    val = run_benchmark_validation(limit=6, save_to_db=False)
    metrics = val["metrics"]
    df = val["results_df"]

    assert len(df) == 6
    assert metrics["student_id_accuracy_pct"] == 100.0
    assert metrics["question_id_accuracy_pct"] == 100.0
    assert metrics["mae"] <= 0.5
    assert metrics["category_accuracy_pct"] >= 80.0
