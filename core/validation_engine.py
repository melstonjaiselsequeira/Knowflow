"""
Dataset Benchmark Validation Engine.
Strictly adheres to the anti-leakage requirement:
1. Loads each sample answer image from answer_images/
2. Performs real OCR on the image
3. Extracts student_id, question_id, question_text, and student_answer
4. Evaluates the OCR-extracted answer using the real rubric evaluation engine
5. ONLY AFTER prediction is complete, compares predicted marks, category, and OCR output
   against the benchmark labels in student_answers.csv.
"""
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
import numpy as np
import pandas as pd

from config import DATA_DIR, STUDENT_ANSWERS_CSV, ensure_dataset_available, logger
from database.database import get_all_questions, get_rubrics_for_question, get_settings
from core.ocr_engine import perform_ocr_on_image
from core.question_identifier import identify_question
from core.evaluation_engine import evaluate_student_answer


def run_benchmark_validation(
    limit: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    save_to_db: bool = False
) -> Dict[str, Any]:
    """
    Executes the end-to-end OCR + Evaluation pipeline on the 24 sample answer images
    and computes validation metrics against student_answers.csv AFTER predictions are generated.
    """
    ensure_dataset_available()
    if not STUDENT_ANSWERS_CSV.exists():
        raise FileNotFoundError(f"Benchmark file not found at {STUDENT_ANSWERS_CSV}")

    bench_df = pd.read_csv(STUDENT_ANSWERS_CSV)
    if limit is not None and limit > 0:
        bench_df = bench_df.head(limit)

    questions_bank = get_all_questions()
    settings = get_settings()
    total_samples = len(bench_df)

    validation_rows: List[Dict[str, Any]] = []

    for idx, row in bench_df.iterrows():
        rel_img_path = str(row["answer_image"]).strip()
        img_path = DATA_DIR / rel_img_path

        if progress_callback:
            progress_callback(int(idx) + 1, total_samples, f"Processing {img_path.name}...")

        # STEP 1-3: Perform real OCR on the image file (NO CSV text or labels passed!)
        ocr_res = perform_ocr_on_image(
            image_source=img_path,
            apply_denoise=True,
            apply_clahe=True,
            apply_threshold=False,
            apply_deskew=False,
            confidence_warning_threshold=float(settings.get("ocr_confidence_warning_threshold", 0.75)),
            engine_preference=str(settings.get("ocr_engine_preference", "auto"))
        )

        ocr_sid = ocr_res.get("student_id") or "UNKNOWN"
        ocr_qid = ocr_res.get("question_id")
        ocr_qtext = ocr_res.get("question_text", "")
        ocr_answer = ocr_res.get("student_answer", "")
        ocr_conf = float(ocr_res.get("ocr_confidence", 0.0))

        # Identify question from OCR output
        q_ident = identify_question(
            extracted_question_id=ocr_qid,
            extracted_question_text=ocr_qtext,
            extracted_answer_text=ocr_answer,
            questions_bank=questions_bank
        )
        matched_q = q_ident.get("question_record")
        predicted_qid = matched_q["question_id"] if matched_q else (ocr_qid or "UNKNOWN")

        # STEP 4: Evaluate OCR-extracted student answer using real evaluation engine
        if matched_q:
            rubrics = get_rubrics_for_question(matched_q["question_id"])
            eval_res = evaluate_student_answer(
                student_id=ocr_sid,
                question_id=matched_q["question_id"],
                student_answer=ocr_answer,
                question_record=matched_q,
                rubric_items=rubrics,
                ocr_confidence=ocr_conf,
                ocr_raw_text=ocr_res.get("raw_text", ""),
                image_filename=img_path.name,
                settings=settings
            )
            predicted_marks = float(eval_res["preliminary_marks"])
            predicted_category = str(eval_res["answer_relevance"])
            tfidf_sim = float(eval_res["tfidf_similarity"])
            sem_sim = float(eval_res["semantic_similarity"])
            covered_cnt = len(eval_res["covered_concepts"])

            if save_to_db:
                from database.database import save_evaluation
                save_evaluation(eval_res)
        else:
            predicted_marks = 0.0
            predicted_category = "Irrelevant"
            tfidf_sim = 0.0
            sem_sim = 0.0
            covered_cnt = 0

        # STEP 5: Post-Prediction Comparison with Benchmark Ground Truth
        true_sid = str(row["student_id"]).strip()
        true_qid = str(row["question_id"]).strip()
        true_answer_text = str(row["student_answer_text_for_validation_only"]).strip()
        expected_marks = float(row["expected_marks_out_of_5"])
        expected_category = str(row["expected_category"]).strip()

        sid_correct = (ocr_sid.upper() == true_sid.upper())
        qid_correct = (predicted_qid.upper() == true_qid.upper())

        # Character-level OCR accuracy vs validation text
        ocr_text_similarity = round(
            SequenceMatcher(None, ocr_answer.lower().strip(), true_answer_text.lower().strip()).ratio(),
            4
        )
        marks_diff = round(predicted_marks - expected_marks, 2)
        abs_error = round(abs(marks_diff), 2)
        exact_score_match = (abs_error < 1e-4)
        within_one_mark = (abs_error <= 1.0)
        category_match = (predicted_category.lower() == expected_category.lower())

        validation_rows.append({
            "image_filename": img_path.name,
            "expected_student_id": true_sid,
            "ocr_student_id": ocr_sid,
            "student_id_correct": sid_correct,
            "expected_question_id": true_qid,
            "ocr_question_id": predicted_qid,
            "question_id_correct": qid_correct,
            "ocr_extracted_answer": ocr_answer,
            "validation_benchmark_answer": true_answer_text,
            "ocr_text_accuracy": ocr_text_similarity,
            "ocr_confidence": round(ocr_conf, 4),
            "ocr_engine": ocr_res.get("ocr_engine_used", "EasyOCR"),
            "predicted_marks": predicted_marks,
            "benchmark_marks": expected_marks,
            "marks_difference": marks_diff,
            "absolute_error": abs_error,
            "exact_score_match": exact_score_match,
            "within_1_mark": within_one_mark,
            "predicted_category": predicted_category,
            "expected_category": expected_category,
            "category_correct": category_match,
            "tfidf_similarity": tfidf_sim,
            "semantic_similarity": sem_sim,
            "concepts_covered_count": covered_cnt
        })

    results_df = pd.DataFrame(validation_rows)

    # STEP 6: Aggregate Benchmark Summary Metrics
    n = len(results_df)
    if n == 0:
        return {"results_df": results_df, "metrics": {}, "confusion_matrix": {}}

    mae = round(float(results_df["absolute_error"].mean()), 4)
    rmse = round(float(np.sqrt((results_df["absolute_error"] ** 2).mean())), 4)
    exact_acc = round(float(results_df["exact_score_match"].mean()) * 100.0, 2)
    within_1_acc = round(float(results_df["within_1_mark"].mean()) * 100.0, 2)
    sid_acc = round(float(results_df["student_id_correct"].mean()) * 100.0, 2)
    qid_acc = round(float(results_df["question_id_correct"].mean()) * 100.0, 2)
    ocr_text_acc = round(float(results_df["ocr_text_accuracy"].mean()) * 100.0, 2)
    avg_ocr_conf = round(float(results_df["ocr_confidence"].mean()) * 100.0, 2)
    cat_acc = round(float(results_df["category_correct"].mean()) * 100.0, 2)

    # Category Confusion Matrix
    categories = ["Relevant", "Partially relevant", "Irrelevant"]
    conf_matrix = {true_cat: {pred_cat: 0 for pred_cat in categories} for true_cat in categories}
    for _, r in results_df.iterrows():
        t_c = r["expected_category"]
        p_c = r["predicted_category"]
        if t_c in conf_matrix and p_c in conf_matrix[t_c]:
            conf_matrix[t_c][p_c] += 1

    # Per-question performance summary
    per_question = (
        results_df.groupby("expected_question_id", as_index=False)
        .agg(
            samples=("image_filename", "count"),
            avg_predicted_marks=("predicted_marks", "mean"),
            avg_benchmark_marks=("benchmark_marks", "mean"),
            mae=("absolute_error", "mean"),
            exact_accuracy=("exact_score_match", lambda s: round(float(s.mean()) * 100.0, 1)),
            category_accuracy=("category_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            ocr_accuracy=("ocr_text_accuracy", lambda s: round(float(s.mean()) * 100.0, 1)),
        )
    )

    metrics = {
        "total_samples": n,
        "mae": mae,
        "rmse": rmse,
        "exact_score_accuracy_pct": exact_acc,
        "within_1_mark_accuracy_pct": within_1_acc,
        "student_id_accuracy_pct": sid_acc,
        "question_id_accuracy_pct": qid_acc,
        "ocr_text_similarity_pct": ocr_text_acc,
        "avg_ocr_confidence_pct": avg_ocr_conf,
        "category_accuracy_pct": cat_acc,
    }

    return {
        "results_df": results_df,
        "metrics": metrics,
        "confusion_matrix": conf_matrix,
        "per_question_df": per_question
    }
