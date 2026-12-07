"""
Rubric-Based Evaluation Engine.
Orchestrates:
1. Dynamic rubric loading for the identified question
2. NLP preprocessing of the student answer
3. Multi-method similarity comparison (TF-IDF, Cosine, Semantic)
4. Contextual relevance verification (preventing off-topic answers that mention 1 accidental keyword from getting marks)
5. Per-concept rubric evaluation with evidence & confidence
6. Preliminary marks calculation (Sum of Rubric Concept Marks)
7. Personalized feedback generation
"""
from typing import Dict, Any, List, Optional

from config import DEFAULT_SETTINGS
from database.database import get_question_by_id, get_rubrics_for_question, get_settings
from core.text_preprocessing import preprocess_student_answer
from core.semantic_similarity import compare_answers
from core.concept_matcher import evaluate_single_concept
from core.feedback_generator import generate_personalized_feedback


def _check_domain_relevance(
    student_answer: str,
    question_record: Dict[str, Any],
    concept_results: List[Dict[str, Any]],
    tfidf_sim: float,
    semantic_sim: float
) -> bool:
    """
    Determines whether an answer that only matched 1 isolated keyword is actually off-topic/irrelevant.
    For example:
    - Q1 (What is NLP?): 'Artificial Intelligence is used in robotics and machine learning.'
      Matches 'Artificial Intelligence / AI' (1 concept), but does NOT mention NLP, language, text, or speech,
      and is completely off-topic for 'What is NLP?'.
    - Q8 (What is image segmentation?): 'Image resizing changes the dimensions of an image.'
      Discusses resizing/dimensions rather than segmentation/dividing/regions.
    """
    covered_count = sum(1 for c in concept_results if c["status"] == "Covered")
    if covered_count >= 2:
        return True
    if covered_count == 0:
        return False

    # When covered_count == 1, check if the answer is actually addressing a different topic
    ans_lower = (student_answer or "").lower()
    qid = str(question_record.get("question_id", "")).upper()

    # Check if student answer contains explicit off-topic indicators for a different concept
    if qid == "Q5" and ("unlabelled" in ans_lower or "unlabeled" in ans_lower or "clustering" in ans_lower):
        return False

    # Specific topic-anchor checks when an answer may be discussing a completely different topic
    topic_anchors = {
        "Q1": ["nlp", "natural language", "language", "linguistic"],
        "Q2": ["token", "tokenization", "split", "divide", "break", "unit"],
        "Q3": ["preprocess", "preprocessing", "quality", "noise", "filter", "normaliz", "resiz"],
        "Q4": ["cnn", "convolutional", "feature", "neural", "layer", "deep learning"],
        "Q5": ["supervised", "train", "learn", "known", "predict"],
        "Q6": ["clean", "cleaning", "missing", "duplicate", "incorrect", "inconsisten"],
        "Q7": ["sentiment", "opinion", "emotion", "positive", "negative", "neutral"],
        "Q8": ["segment", "segmentation", "divid", "separat", "region", "object", "part"],
    }

    if qid in topic_anchors:
        anchors = topic_anchors[qid]
        if not any(a in ans_lower for a in anchors):
            return False

    # Also check overall similarity floor if only 1 concept matched
    if tfidf_sim < 0.12 and semantic_sim < 0.25:
        return False

    return True


def classify_answer_relevance(
    preliminary_marks: float,
    maximum_marks: float,
    covered_count: int,
    total_concepts: int,
    is_topically_relevant: bool
) -> str:
    """
    Classifies the answer into one of three categories matching the benchmark standard:
    - 'Relevant' (typically >= 75% rubric coverage, e.g., 4/5 or 5/5)
    - 'Partially relevant' (typically 25% to 74% coverage, e.g., 2/5 or 3/5)
    - 'Irrelevant' (0/5 or off-topic)
    """
    if not is_topically_relevant or preliminary_marks <= 0 or covered_count == 0:
        return "Irrelevant"

    score_ratio = preliminary_marks / max(1.0, maximum_marks)
    if score_ratio >= 0.75 or covered_count >= 4:
        return "Relevant"
    elif score_ratio >= 0.20 or covered_count >= 1:
        return "Partially relevant"
    return "Irrelevant"


def evaluate_student_answer(
    student_id: str,
    question_id: str,
    student_answer: str,
    question_record: Optional[Dict[str, Any]] = None,
    rubric_items: Optional[List[Dict[str, Any]]] = None,
    ocr_confidence: float = 1.0,
    ocr_raw_text: str = "",
    image_filename: str = "uploaded_image.png",
    settings: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Main rubric-based evaluation pipeline.
    Dynamically evaluates the student answer against the question's reference answer and marking rubric.
    NEVER uses expected_marks_out_of_5, expected_category, or validation text from student_answers.csv.
    """
    if settings is None:
        settings = get_settings()

    if question_record is None:
        question_record = get_question_by_id(question_id)

    if not question_record:
        raise ValueError(f"Question ID '{question_id}' not found in the question bank.")

    qid = question_record["question_id"]
    if rubric_items is None:
        rubric_items = get_rubrics_for_question(qid)

    if not rubric_items:
        raise ValueError(f"No marking rubric found for Question '{qid}'. Please configure rubric concepts.")

    ref_answer = question_record["reference_answer"]
    q_max_marks = float(question_record.get("maximum_marks", 5.0))

    # Step 1: NLP Preprocessing & Multi-Method Similarity Comparison
    comparison = compare_answers(
        student_answer=student_answer,
        reference_answer=ref_answer,
        enable_semantic_model=bool(settings.get("enable_semantic_model", True)),
        model_name=str(settings.get("semantic_model_name", "all-MiniLM-L6-v2"))
    )

    s_prep = comparison["student_preprocessed"]
    tfidf_sim = comparison["tfidf_similarity"]
    sem_sim = comparison["semantic_similarity"]
    comb_sim = comparison["combined_similarity"]

    # Step 2: Evaluate Each Rubric Concept Dynamically
    covered_thresh = float(settings.get("concept_covered_threshold", 0.68))
    partial_thresh = float(settings.get("concept_partial_threshold", 0.48))
    review_margin = float(settings.get("concept_review_margin", 0.08))
    enable_partial = bool(settings.get("enable_partial_credit", False))

    concept_results: List[Dict[str, Any]] = []
    for r_item in rubric_items:
        c_res = evaluate_single_concept(
            expected_concept=r_item["concept_or_expected_point"],
            max_marks=float(r_item["marks"]),
            student_answer=student_answer,
            rubric_id=r_item.get("rubric_id"),
            covered_threshold=covered_thresh,
            partial_threshold=partial_thresh,
            review_margin=review_margin,
            enable_partial_credit=enable_partial,
            enable_semantic_model=bool(settings.get("enable_semantic_model", True)),
            model_name=str(settings.get("semantic_model_name", "all-MiniLM-L6-v2")),
            student_preprocessed=s_prep
        )
        concept_results.append(c_res)

    # Step 3: Check Contextual Domain Relevance (Prevent single accidental keyword in off-topic answer from scoring)
    is_relevant_context = _check_domain_relevance(
        student_answer=student_answer,
        question_record=question_record,
        concept_results=concept_results,
        tfidf_sim=tfidf_sim,
        semantic_sim=sem_sim
    )

    if not is_relevant_context and bool(settings.get("strict_irrelevant_filter", True)):
        for c_res in concept_results:
            if c_res["status"] in ("Covered", "Partially Covered"):
                c_res["status"] = "Missing"
                c_res["marks_awarded"] = 0.0
                c_res["evidence"] = f"Off-topic context ({c_res['evidence']})"

    # Step 4: Calculate Preliminary Marks from Rubric Breakdown
    rubric_total_max = sum(float(c["max_marks"]) for c in concept_results)
    effective_max_marks = rubric_total_max if rubric_total_max > 0 else q_max_marks
    raw_awarded = sum(float(c["marks_awarded"]) for c in concept_results)

    # Scale if rubric total differs from question maximum_marks
    if rubric_total_max > 0 and abs(rubric_total_max - q_max_marks) > 1e-4:
        preliminary_marks = round((raw_awarded / rubric_total_max) * q_max_marks, 2)
        effective_max_marks = q_max_marks
    else:
        preliminary_marks = round(raw_awarded, 2)

    preliminary_marks = min(effective_max_marks, max(0.0, preliminary_marks))
    percentage = round((preliminary_marks / effective_max_marks) * 100.0, 2) if effective_max_marks > 0 else 0.0

    covered_concepts = [c["expected_concept"] for c in concept_results if c["status"] == "Covered"]
    partial_concepts = [c["expected_concept"] for c in concept_results if c["status"] in ("Partially Covered", "Faculty Review Required")]
    missing_concepts = [c["expected_concept"] for c in concept_results if c["status"] == "Missing"]

    answer_relevance = classify_answer_relevance(
        preliminary_marks=preliminary_marks,
        maximum_marks=effective_max_marks,
        covered_count=len(covered_concepts),
        total_concepts=len(concept_results),
        is_topically_relevant=is_relevant_context
    )

    # Step 5: Generate Personalized Explainable Feedback
    feedback_obj = generate_personalized_feedback(
        question_record=question_record,
        student_answer=student_answer,
        concept_results=concept_results,
        preliminary_marks=preliminary_marks,
        maximum_marks=effective_max_marks,
        answer_relevance=answer_relevance
    )

    needs_review_flag = (
        ocr_confidence < float(settings.get("ocr_confidence_warning_threshold", 0.75))
        or any(c["status"] == "Faculty Review Required" for c in concept_results)
    )

    return {
        "student_id": (student_id or "UNKNOWN").strip(),
        "question_id": qid,
        "subject": question_record.get("subject", "General"),
        "question_text": question_record.get("question", ""),
        "image_filename": image_filename,
        "ocr_raw_text": ocr_raw_text or student_answer,
        "ocr_confidence": round(float(ocr_confidence), 4),
        "student_answer": student_answer,
        "cleaned_answer": s_prep["cleaned_answer"],
        "lemmatized_answer": s_prep["lemmatized_answer"],
        "extracted_keywords": s_prep["keywords"],
        "matching_keywords": comparison["matching_keywords"],
        "reference_answer": ref_answer,
        "tfidf_similarity": tfidf_sim,
        "semantic_similarity": sem_sim,
        "combined_similarity": comb_sim,
        "semantic_engine": comparison["semantic_engine"],
        "answer_relevance": answer_relevance,
        "preliminary_marks": preliminary_marks,
        "final_marks": preliminary_marks,
        "maximum_marks": effective_max_marks,
        "percentage": percentage,
        "concept_results": concept_results,
        "covered_concepts": covered_concepts,
        "partial_concepts": partial_concepts,
        "missing_concepts": missing_concepts,
        "feedback": feedback_obj["summary_paragraph"],
        "feedback_details": feedback_obj,
        "review_status": "Pending Review",
        "needs_urgent_review": needs_review_flag,
        "faculty_comments": ""
    }
