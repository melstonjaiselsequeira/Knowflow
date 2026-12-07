"""
SQLite Database Manager for Intelligent Student Assignment Evaluation Assistant.
Handles automatic initialization, schema creation, CSV seeding, and CRUD operations
for questions, rubrics, evaluations, concept breakdowns, and faculty reviews.
"""
import sqlite3
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd

from config import (
    DB_PATH,
    SCHEMA_PATH,
    QUESTIONS_CSV,
    RUBRIC_CSV,
    DEFAULT_SETTINGS,
    ensure_dataset_available,
    logger
)


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Returns a SQLite connection with row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database(db_path: Path = DB_PATH, force_reseed: bool = False) -> bool:
    """
    Initializes database tables from schema.sql and seeds questions & rubrics from CSV
    if tables are empty or force_reseed is True.
    """
    try:
        ensure_dataset_available()
        conn = get_connection(db_path)
        cursor = conn.cursor()

        if SCHEMA_PATH.exists():
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            cursor.executescript(schema_sql)
        else:
            logger.error(f"Schema file not found at {SCHEMA_PATH}")
            return False

        # Check if questions need seeding
        cursor.execute("SELECT COUNT(*) as cnt FROM questions")
        q_count = cursor.fetchone()["cnt"]

        if q_count == 0 or force_reseed:
            seed_from_csv(conn)

        # Seed default settings if missing
        for k, v in DEFAULT_SETTINGS.items():
            cursor.execute(
                "INSERT OR IGNORE INTO app_settings (setting_key, setting_value) VALUES (?, ?)",
                (k, json.dumps(v))
            )

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Database initialization error: {e}")
        return False


def seed_from_csv(conn: sqlite3.Connection) -> None:
    """Seeds questions and rubrics tables from questions.csv and marking_rubric.csv."""
    cursor = conn.cursor()

    if QUESTIONS_CSV.exists():
        q_df = pd.read_csv(QUESTIONS_CSV)
        for _, row in q_df.iterrows():
            cursor.execute(
                """
                INSERT INTO questions
                (question_id, subject, question, maximum_marks, reference_answer, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(question_id) DO UPDATE SET
                    subject = excluded.subject,
                    question = excluded.question,
                    maximum_marks = excluded.maximum_marks,
                    reference_answer = excluded.reference_answer,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    str(row["question_id"]).strip(),
                    str(row["subject"]).strip(),
                    str(row["question"]).strip(),
                    float(row["maximum_marks"]),
                    str(row["reference_answer"]).strip(),
                )
            )
        logger.info(f"Seeded {len(q_df)} questions from CSV.")

    if RUBRIC_CSV.exists():
        cursor.execute("DELETE FROM rubrics")
        r_df = pd.read_csv(RUBRIC_CSV)
        for _, row in r_df.iterrows():
            cursor.execute(
                """
                INSERT INTO rubrics (question_id, concept_or_expected_point, marks)
                VALUES (?, ?, ?)
                """,
                (
                    str(row["question_id"]).strip(),
                    str(row["concept_or_expected_point"]).strip(),
                    float(row["marks"]),
                )
            )
        logger.info(f"Seeded {len(r_df)} rubric items from CSV.")

    conn.commit()


# =====================================================================
# QUESTIONS CRUD
# =====================================================================

def get_all_questions(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM questions ORDER BY question_id ASC")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_question_by_id(question_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    if not question_id:
        return None
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM questions WHERE UPPER(question_id) = UPPER(?)", (question_id.strip(),))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def upsert_question(
    question_id: str,
    subject: str,
    question: str,
    maximum_marks: float,
    reference_answer: str,
    db_path: Path = DB_PATH
) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO questions (question_id, subject, question, maximum_marks, reference_answer, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(question_id) DO UPDATE SET
                subject = excluded.subject,
                question = excluded.question,
                maximum_marks = excluded.maximum_marks,
                reference_answer = excluded.reference_answer,
                updated_at = CURRENT_TIMESTAMP
            """,
            (question_id.strip().upper(), subject.strip(), question.strip(), float(maximum_marks), reference_answer.strip())
        )
        conn.commit()
        conn.close()
        sync_questions_to_csv(db_path)
        return True
    except Exception as e:
        logger.error(f"Failed to upsert question {question_id}: {e}")
        return False


def count_evaluations_for_question(question_id: str, db_path: Path = DB_PATH) -> int:
    """Returns the number of stored evaluations referencing a question."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) as cnt FROM evaluations WHERE UPPER(question_id) = UPPER(?)",
        (question_id.strip(),)
    )
    cnt = int(cursor.fetchone()["cnt"])
    conn.close()
    return cnt


def delete_question(question_id: str, db_path: Path = DB_PATH, delete_linked_evaluations: bool = False) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        qid = question_id.strip()
        cursor.execute("SELECT COUNT(*) as cnt FROM evaluations WHERE UPPER(question_id) = UPPER(?)", (qid,))
        linked_cnt = int(cursor.fetchone()["cnt"])
        if linked_cnt > 0:
            if not delete_linked_evaluations:
                logger.warning(
                    f"Cannot delete question {qid}: {linked_cnt} evaluation(s) reference it."
                )
                conn.close()
                return False
            cursor.execute("DELETE FROM evaluations WHERE UPPER(question_id) = UPPER(?)", (qid,))

        cursor.execute("DELETE FROM rubrics WHERE UPPER(question_id) = UPPER(?)", (qid,))
        cursor.execute("DELETE FROM questions WHERE UPPER(question_id) = UPPER(?)", (qid,))
        conn.commit()
        conn.close()
        sync_questions_to_csv(db_path)
        sync_rubrics_to_csv(db_path)
        return True
    except Exception as e:
        logger.error(f"Failed to delete question {question_id}: {e}")
        return False


def sync_questions_to_csv(db_path: Path = DB_PATH) -> None:
    """Keeps data/questions.csv synchronized when questions are modified in the UI."""
    try:
        questions = get_all_questions(db_path)
        if questions and db_path == DB_PATH:
            df = pd.DataFrame(questions)[["question_id", "subject", "question", "maximum_marks", "reference_answer"]]
            # Convert integer maximum marks nicely if whole numbers
            df["maximum_marks"] = df["maximum_marks"].apply(lambda x: int(x) if float(x).is_integer() else x)
            df.to_csv(QUESTIONS_CSV, index=False)
    except Exception as e:
        logger.warning(f"Could not sync questions to CSV: {e}")


# =====================================================================
# RUBRICS CRUD
# =====================================================================

def get_rubrics_for_question(question_id: str, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM rubrics WHERE UPPER(question_id) = UPPER(?) ORDER BY rubric_id ASC",
        (question_id.strip(),)
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_all_rubrics(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM rubrics ORDER BY question_id ASC, rubric_id ASC")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def add_rubric_concept(question_id: str, concept: str, marks: float, db_path: Path = DB_PATH) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO rubrics (question_id, concept_or_expected_point, marks) VALUES (?, ?, ?)",
            (question_id.strip().upper(), concept.strip(), float(marks))
        )
        conn.commit()
        conn.close()
        sync_rubrics_to_csv(db_path)
        return True
    except Exception as e:
        logger.error(f"Error adding rubric concept: {e}")
        return False


def update_rubric_concept(rubric_id: int, concept: str, marks: float, db_path: Path = DB_PATH) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE rubrics SET concept_or_expected_point = ?, marks = ? WHERE rubric_id = ?",
            (concept.strip(), float(marks), int(rubric_id))
        )
        conn.commit()
        conn.close()
        sync_rubrics_to_csv(db_path)
        return True
    except Exception as e:
        logger.error(f"Error updating rubric concept {rubric_id}: {e}")
        return False


def delete_rubric_concept(rubric_id: int, db_path: Path = DB_PATH) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM rubrics WHERE rubric_id = ?", (int(rubric_id),))
        conn.commit()
        conn.close()
        sync_rubrics_to_csv(db_path)
        return True
    except Exception as e:
        logger.error(f"Error deleting rubric concept {rubric_id}: {e}")
        return False


def replace_question_rubrics(question_id: str, concepts_list: List[Dict[str, Any]], db_path: Path = DB_PATH) -> bool:
    """Replaces all rubric items for a given question in a single transaction."""
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM rubrics WHERE UPPER(question_id) = UPPER(?)", (question_id.strip(),))
        for item in concepts_list:
            concept_text = str(item.get("concept_or_expected_point", "")).strip()
            if concept_text:
                cursor.execute(
                    "INSERT INTO rubrics (question_id, concept_or_expected_point, marks) VALUES (?, ?, ?)",
                    (question_id.strip().upper(), concept_text, float(item.get("marks", 1.0)))
                )
        conn.commit()
        conn.close()
        sync_rubrics_to_csv(db_path)
        return True
    except Exception as e:
        logger.error(f"Failed replacing rubrics for {question_id}: {e}")
        return False


def sync_rubrics_to_csv(db_path: Path = DB_PATH) -> None:
    """Keeps data/marking_rubric.csv synchronized when rubrics are edited in UI."""
    try:
        rubrics = get_all_rubrics(db_path)
        if rubrics and db_path == DB_PATH:
            df = pd.DataFrame(rubrics)[["question_id", "concept_or_expected_point", "marks"]]
            df["marks"] = df["marks"].apply(lambda x: int(x) if float(x).is_integer() else x)
            df.to_csv(RUBRIC_CSV, index=False)
    except Exception as e:
        logger.warning(f"Could not sync rubrics to CSV: {e}")


# =====================================================================
# EVALUATIONS & FACULTY REVIEWS CRUD
# =====================================================================

def save_evaluation(eval_data: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    """
    Saves a complete evaluation record and its concept breakdown to SQLite.
    Returns the evaluation_id.
    """
    evaluation_id = eval_data.get("evaluation_id") or f"EVAL-{uuid.uuid4().hex[:8].upper()}"
    conn = get_connection(db_path)
    cursor = conn.cursor()

    keywords = eval_data.get("extracted_keywords", [])
    if isinstance(keywords, list):
        keywords_str = json.dumps(keywords)
    else:
        keywords_str = str(keywords)

    prelim_marks = float(eval_data.get("preliminary_marks", 0.0))
    final_marks = float(eval_data.get("final_marks", prelim_marks))
    max_marks = float(eval_data.get("maximum_marks", 5.0))
    percentage = round((final_marks / max_marks) * 100.0, 2) if max_marks > 0 else 0.0

    cursor.execute(
        """
        INSERT INTO evaluations (
            evaluation_id, student_id, question_id, subject, question_text,
            image_filename, ocr_raw_text, ocr_confidence, student_answer,
            cleaned_answer, extracted_keywords, reference_answer,
            tfidf_similarity, semantic_similarity, combined_similarity,
            answer_relevance, preliminary_marks, final_marks, maximum_marks,
            percentage, review_status, feedback, faculty_comments,
            reviewed_by, reviewed_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(evaluation_id) DO UPDATE SET
            student_id = excluded.student_id,
            question_id = excluded.question_id,
            subject = excluded.subject,
            question_text = excluded.question_text,
            student_answer = excluded.student_answer,
            cleaned_answer = excluded.cleaned_answer,
            extracted_keywords = excluded.extracted_keywords,
            tfidf_similarity = excluded.tfidf_similarity,
            semantic_similarity = excluded.semantic_similarity,
            combined_similarity = excluded.combined_similarity,
            answer_relevance = excluded.answer_relevance,
            preliminary_marks = excluded.preliminary_marks,
            final_marks = excluded.final_marks,
            maximum_marks = excluded.maximum_marks,
            percentage = excluded.percentage,
            review_status = excluded.review_status,
            feedback = excluded.feedback,
            faculty_comments = excluded.faculty_comments,
            reviewed_by = excluded.reviewed_by,
            reviewed_at = excluded.reviewed_at
        """,
        (
            evaluation_id,
            str(eval_data.get("student_id", "UNKNOWN")).strip(),
            str(eval_data.get("question_id", "UNKNOWN")).strip(),
            str(eval_data.get("subject", "General")),
            str(eval_data.get("question_text", "")),
            str(eval_data.get("image_filename", "uploaded_image.png")),
            str(eval_data.get("ocr_raw_text", "")),
            float(eval_data.get("ocr_confidence", 0.0)),
            str(eval_data.get("student_answer", "")),
            str(eval_data.get("cleaned_answer", "")),
            keywords_str,
            str(eval_data.get("reference_answer", "")),
            float(eval_data.get("tfidf_similarity", 0.0)),
            float(eval_data.get("semantic_similarity", 0.0)),
            float(eval_data.get("combined_similarity", 0.0)),
            str(eval_data.get("answer_relevance", "Relevant")),
            prelim_marks,
            final_marks,
            max_marks,
            percentage,
            str(eval_data.get("review_status", "Pending Review")),
            str(eval_data.get("feedback", "")),
            str(eval_data.get("faculty_comments", "")),
            eval_data.get("reviewed_by"),
            eval_data.get("reviewed_at"),
            eval_data.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    # Save concept evaluations
    concepts = eval_data.get("concept_results", [])
    if concepts:
        cursor.execute("DELETE FROM evaluation_concepts WHERE evaluation_id = ?", (evaluation_id,))
        for c in concepts:
            cursor.execute(
                """
                INSERT INTO evaluation_concepts (
                    evaluation_id, rubric_id, expected_concept, status,
                    marks_awarded, max_marks, evidence, confidence, faculty_override
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evaluation_id,
                    c.get("rubric_id"),
                    str(c.get("expected_concept", "")),
                    str(c.get("status", "Missing")),
                    float(c.get("marks_awarded", 0.0)),
                    float(c.get("max_marks", 1.0)),
                    str(c.get("evidence", "None")),
                    float(c.get("confidence", 0.0)),
                    int(c.get("faculty_override", 0))
                )
            )

    conn.commit()
    conn.close()
    return evaluation_id


def update_faculty_review(
    evaluation_id: str,
    final_marks: float,
    review_status: str,
    feedback: str,
    faculty_comments: str,
    concept_updates: Optional[List[Dict[str, Any]]] = None,
    student_id: Optional[str] = None,
    question_id: Optional[str] = None,
    student_answer: Optional[str] = None,
    reviewer_name: str = "Faculty Supervisor",
    db_path: Path = DB_PATH
) -> bool:
    """
    Records faculty review edits, overrides, status approval/rejection, and audit trail
    without overwriting original AI preliminary marks.
    """
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM evaluations WHERE evaluation_id = ?", (evaluation_id,))
        existing = cursor.fetchone()
        if not existing:
            conn.close()
            return False

        existing_dict = dict(existing)
        orig_ai_marks = float(existing_dict["preliminary_marks"])
        max_marks = float(existing_dict["maximum_marks"])
        subject_val = existing_dict.get("subject")
        qtext_val = existing_dict.get("question_text")
        ref_val = existing_dict.get("reference_answer")

        # Sync question metadata if faculty reassigned the Question ID
        if question_id and question_id.strip().upper() != str(existing_dict["question_id"]).strip().upper():
            cursor.execute("SELECT * FROM questions WHERE UPPER(question_id) = UPPER(?)", (question_id.strip(),))
            new_q = cursor.fetchone()
            if new_q:
                new_q_dict = dict(new_q)
                question_id = new_q_dict["question_id"]
                subject_val = new_q_dict["subject"]
                qtext_val = new_q_dict["question"]
                ref_val = new_q_dict["reference_answer"]
                max_marks = float(new_q_dict["maximum_marks"])

        prev_status = existing_dict["review_status"]
        percentage = round((float(final_marks) / max_marks) * 100.0, 2) if max_marks > 0 else 0.0
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        changes = []
        if abs(float(final_marks) - float(existing_dict["final_marks"])) > 1e-4:
            changes.append(f"Marks changed from {existing_dict['final_marks']} to {final_marks}")
        if review_status != prev_status:
            changes.append(f"Status changed from '{prev_status}' to '{review_status}'")
        if question_id and question_id.strip().upper() != str(existing_dict["question_id"]).strip().upper():
            changes.append(f"Question ID changed from {existing_dict['question_id']} to {question_id}")
        if student_answer and student_answer.strip() != existing_dict["student_answer"].strip():
            changes.append("Edited OCR student answer text")
        if feedback.strip() != (existing_dict["feedback"] or "").strip():
            changes.append("Modified feedback")

        cursor.execute(
            """
            UPDATE evaluations SET
                student_id = COALESCE(?, student_id),
                question_id = COALESCE(?, question_id),
                subject = ?,
                question_text = ?,
                reference_answer = ?,
                maximum_marks = ?,
                student_answer = COALESCE(?, student_answer),
                final_marks = ?,
                percentage = ?,
                review_status = ?,
                feedback = ?,
                faculty_comments = ?,
                reviewed_by = ?,
                reviewed_at = ?
            WHERE evaluation_id = ?
            """,
            (
                student_id,
                question_id,
                subject_val,
                qtext_val,
                ref_val,
                max_marks,
                student_answer,
                float(final_marks),
                percentage,
                review_status,
                feedback,
                faculty_comments,
                reviewer_name,
                now_str,
                evaluation_id
            )
        )

        if concept_updates is not None:
            cursor.execute("DELETE FROM evaluation_concepts WHERE evaluation_id = ?", (evaluation_id,))
            for c in concept_updates:
                cursor.execute(
                    """
                    INSERT INTO evaluation_concepts (
                        evaluation_id, rubric_id, expected_concept, status,
                        marks_awarded, max_marks, evidence, confidence, faculty_override
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evaluation_id,
                        c.get("rubric_id"),
                        str(c.get("expected_concept", "")),
                        str(c.get("status", "Missing")),
                        float(c.get("marks_awarded", 0.0)),
                        float(c.get("max_marks", 1.0)),
                        str(c.get("evidence", "None")),
                        float(c.get("confidence", 0.0)),
                        int(c.get("faculty_override", 1))
                    )
                )
            changes.append("Updated rubric concept breakdown")

        cursor.execute(
            """
            INSERT INTO faculty_reviews (
                evaluation_id, original_ai_marks, final_faculty_marks,
                previous_status, new_status, changes_summary, comments,
                reviewer_name, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation_id,
                orig_ai_marks,
                float(final_marks),
                prev_status,
                review_status,
                "; ".join(changes) if changes else "Reviewed without score change",
                faculty_comments,
                reviewer_name,
                now_str
            )
        )

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error updating faculty review for {evaluation_id}: {e}")
        return False


def get_evaluation_by_id(evaluation_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM evaluations WHERE evaluation_id = ?", (evaluation_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return None

    eval_dict = dict(row)
    try:
        eval_dict["extracted_keywords"] = json.loads(eval_dict.get("extracted_keywords") or "[]")
    except Exception:
        eval_dict["extracted_keywords"] = []

    cursor.execute(
        "SELECT * FROM evaluation_concepts WHERE evaluation_id = ? ORDER BY concept_eval_id ASC",
        (evaluation_id,)
    )
    eval_dict["concept_results"] = [dict(c) for c in cursor.fetchall()]

    cursor.execute(
        "SELECT * FROM faculty_reviews WHERE evaluation_id = ? ORDER BY review_id DESC",
        (evaluation_id,)
    )
    eval_dict["review_history"] = [dict(r) for r in cursor.fetchall()]

    conn.close()
    return eval_dict


def get_all_evaluations(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM evaluations ORDER BY created_at DESC")
    rows = [dict(r) for r in cursor.fetchall()]

    if not rows:
        conn.close()
        return []

    # Batch-fetch concepts and review history in 2 queries instead of N+1
    cursor.execute("SELECT * FROM evaluation_concepts ORDER BY concept_eval_id ASC")
    concepts_by_eval: Dict[str, List[Dict[str, Any]]] = {}
    for c in cursor.fetchall():
        c_dict = dict(c)
        concepts_by_eval.setdefault(c_dict["evaluation_id"], []).append(c_dict)

    cursor.execute("SELECT * FROM faculty_reviews ORDER BY review_id DESC")
    reviews_by_eval: Dict[str, List[Dict[str, Any]]] = {}
    for rev in cursor.fetchall():
        rev_dict = dict(rev)
        reviews_by_eval.setdefault(rev_dict["evaluation_id"], []).append(rev_dict)

    for r in rows:
        try:
            r["extracted_keywords"] = json.loads(r.get("extracted_keywords") or "[]")
        except Exception:
            r["extracted_keywords"] = []
        r["concept_results"] = concepts_by_eval.get(r["evaluation_id"], [])
        r["review_history"] = reviews_by_eval.get(r["evaluation_id"], [])

    conn.close()
    return rows


def get_sidebar_stats(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Lightweight aggregate counts for sidebar status panel without N+1 queries."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) as cnt FROM questions")
    q_cnt = int(cursor.fetchone()["cnt"])
    cursor.execute(
        """
        SELECT
            COUNT(*) as total_evals,
            COALESCE(SUM(CASE WHEN review_status = 'Pending Review' THEN 1 ELSE 0 END), 0) as pending_cnt
        FROM evaluations
        """
    )
    ev_row = cursor.fetchone()
    conn.close()
    return {
        "questions_count": q_cnt,
        "total_evaluations": int(ev_row["total_evals"]),
        "pending_reviews": int(ev_row["pending_cnt"]),
    }


def delete_evaluation(evaluation_id: str, db_path: Path = DB_PATH) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM evaluation_concepts WHERE evaluation_id = ?", (evaluation_id,))
        cursor.execute("DELETE FROM faculty_reviews WHERE evaluation_id = ?", (evaluation_id,))
        cursor.execute("DELETE FROM evaluations WHERE evaluation_id = ?", (evaluation_id,))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error deleting evaluation {evaluation_id}: {e}")
        return False


def clear_all_evaluations(db_path: Path = DB_PATH) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM evaluation_concepts")
        cursor.execute("DELETE FROM faculty_reviews")
        cursor.execute("DELETE FROM evaluations")
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error clearing evaluations: {e}")
        return False


# =====================================================================
# SETTINGS CRUD
# =====================================================================

def get_settings(db_path: Path = DB_PATH) -> Dict[str, Any]:
    settings = dict(DEFAULT_SETTINGS)
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT setting_key, setting_value FROM app_settings")
        for row in cursor.fetchall():
            try:
                settings[row["setting_key"]] = json.loads(row["setting_value"])
            except Exception:
                settings[row["setting_key"]] = row["setting_value"]
        conn.close()
    except Exception as e:
        logger.warning(f"Using default settings due to DB read error: {e}")
    return settings


def save_settings(new_settings: Dict[str, Any], db_path: Path = DB_PATH) -> bool:
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        for k, v in new_settings.items():
            cursor.execute(
                """
                INSERT INTO app_settings (setting_key, setting_value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (k, json.dumps(v))
            )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error saving settings: {e}")
        return False
