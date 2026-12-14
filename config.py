"""
Configuration settings for the Intelligent Student Assignment Evaluation Assistant.
Provides centralized path resolution, dataset discovery, and evaluation thresholds.
"""
import os
import zipfile
import shutil
import logging
from pathlib import Path
from typing import Dict, Any

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
LOGS_DIR = BASE_DIR / "logs"

# Ensure required directories exist
for directory in [DATA_DIR, DATABASE_DIR, REPORTS_DIR, ASSETS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Logging setup
LOG_FILE = LOGS_DIR / "app.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AssignmentEvaluator")

# Database configuration
DB_PATH = DATABASE_DIR / "evaluations.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

# Dataset paths
QUESTIONS_CSV = DATA_DIR / "questions.csv"
RUBRIC_CSV = DATA_DIR / "marking_rubric.csv"
STUDENT_ANSWERS_CSV = DATA_DIR / "student_answers.csv"
ANSWER_IMAGES_DIR = DATA_DIR / "answer_images"

# External fallback dataset locations (e.g., Downloads folder or parent workspace)
EXTERNAL_DATASET_CANDIDATES = [
    Path(r"C:\Users\MELSTON\Downloads\MCA_Assignment_Evaluation_Dataset"),
    Path(r"C:\Users\MELSTON\Downloads\MCA_Assignment_Evaluation_Dataset.zip"),
    BASE_DIR.parent / "MCA_Assignment_Evaluation_Dataset",
    BASE_DIR.parent / "MCA_Assignment_Evaluation_Dataset.zip",
    BASE_DIR / "MCA_Assignment_Evaluation_Dataset.zip",
]

# Detect resource-constrained cloud containers (e.g., Streamlit Community Cloud)
IS_CLOUD_ENV = os.path.exists("/mount/src") or bool(os.environ.get("STREAMLIT_SHARING_MODE"))

# Default Evaluation & NLP Configuration
DEFAULT_SETTINGS: Dict[str, Any] = {
    "ocr_confidence_warning_threshold": 0.75,
    "concept_covered_threshold": 0.68,
    "concept_partial_threshold": 0.48,
    "concept_review_margin": 0.08,
    "question_match_threshold": 0.35,
    "enable_semantic_model": not IS_CLOUD_ENV,
    "semantic_model_name": "all-MiniLM-L6-v2",
    "enable_partial_credit": False,
    "strict_irrelevant_filter": True,
    "irrelevant_similarity_floor": 0.14,
    "ocr_engine_preference": "tesseract" if IS_CLOUD_ENV else "auto",  # 'auto', 'easyocr', 'paddleocr', 'tesseract'
}


def ensure_dataset_available() -> bool:
    """
    Ensures the dataset files (questions.csv, marking_rubric.csv, student_answers.csv, answer_images/)
    are available in DATA_DIR. Automatically extracts from ZIP or copies from known folder locations
    if missing.
    """
    required_files = [QUESTIONS_CSV, RUBRIC_CSV, STUDENT_ANSWERS_CSV]
    if all(f.exists() for f in required_files) and ANSWER_IMAGES_DIR.exists():
        return True

    logger.info("Dataset files missing in data/. Searching candidate locations...")
    for candidate in EXTERNAL_DATASET_CANDIDATES:
        if not candidate.exists():
            continue
        try:
            if candidate.is_dir():
                logger.info(f"Copying dataset from directory: {candidate}")
                for item in candidate.iterdir():
                    dest = DATA_DIR / item.name
                    if item.is_dir():
                        if dest.exists():
                            shutil.rmtree(dest)
                        shutil.copytree(item, dest)
                    else:
                        shutil.copy2(item, dest)
                break
            elif candidate.is_file() and candidate.suffix.lower() == ".zip":
                logger.info(f"Extracting dataset from ZIP: {candidate}")
                with zipfile.ZipFile(candidate, "r") as zf:
                    zf.extractall(DATA_DIR)
                # Handle nested folder inside zip if present
                nested = DATA_DIR / "MCA_Assignment_Evaluation_Dataset"
                if nested.exists() and nested.is_dir():
                    for item in nested.iterdir():
                        dest = DATA_DIR / item.name
                        if dest.exists():
                            if dest.is_dir():
                                shutil.rmtree(dest)
                            else:
                                dest.unlink()
                        shutil.move(str(item), str(dest))
                    nested.rmdir()
                break
        except Exception as e:
            logger.error(f"Failed to load dataset from {candidate}: {e}")

    return all(f.exists() for f in required_files)
