"""
Question Identification & Fallback Matching Module.
1. Looks up question by extracted Question ID in database / questions.csv.
2. If Question ID is missing or invalid, implements fallback identification using TF-IDF & Cosine Similarity
   against the faculty question bank.
3. Returns predicted question, confidence score, match method, and whether faculty confirmation is required.
"""
from typing import Dict, Any, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from database.database import get_all_questions, get_question_by_id


def identify_question(
    extracted_question_id: Optional[str],
    extracted_question_text: str,
    extracted_answer_text: str = "",
    questions_bank: Optional[List[Dict[str, Any]]] = None,
    match_threshold: float = 0.35
) -> Dict[str, Any]:
    """
    Identifies the matching faculty question.
    Returns structured dictionary:
    {
        "matched": bool,
        "question_record": dict or None,
        "match_method": "Exact ID Match" | "Fallback TF-IDF Match" | "Unmatched",
        "confidence": float,
        "requires_faculty_confirmation": bool,
        "candidates": list of top candidate matches with similarity scores,
        "message": str
    }
    """
    if questions_bank is None:
        questions_bank = get_all_questions()

    if not questions_bank:
        return {
            "matched": False,
            "question_record": None,
            "match_method": "Unmatched",
            "confidence": 0.0,
            "requires_faculty_confirmation": True,
            "candidates": [],
            "message": "Question bank is empty. Please add questions in Question Management."
        }

    # Step 1: Direct lookup by extracted Question ID
    if extracted_question_id:
        clean_qid = extracted_question_id.strip().upper()
        for q in questions_bank:
            if str(q["question_id"]).strip().upper() == clean_qid:
                # Verify question text consistency if extracted_question_text is present
                text_conf = 1.0
                if extracted_question_text and len(extracted_question_text.strip()) > 5:
                    sim = _compute_question_text_similarity(extracted_question_text, q["question"])
                    text_conf = round(max(0.85, sim), 4)

                return {
                    "matched": True,
                    "question_record": q,
                    "match_method": "Exact ID Match",
                    "confidence": text_conf,
                    "requires_faculty_confirmation": False,
                    "candidates": [{"question_id": q["question_id"], "question": q["question"], "similarity": text_conf}],
                    "message": f"Matched Question {q['question_id']} ({q['subject']}) via extracted Question ID."
                }

    # Step 2: Fallback TF-IDF + Cosine Similarity on extracted question text (and answer context if needed)
    query_text = (extracted_question_text or "").strip()
    if not query_text and extracted_answer_text:
        query_text = extracted_answer_text.strip()

    if not query_text:
        return {
            "matched": False,
            "question_record": None,
            "match_method": "Unmatched",
            "confidence": 0.0,
            "requires_faculty_confirmation": True,
            "candidates": [],
            "message": "Neither Question ID nor Question Text could be extracted. Please manually select the question."
        }

    corpus = []
    for q in questions_bank:
        # Combine question text + key subject/reference terms for rich fallback matching
        q_str = f"{q['question']} {q['question']} {q.get('subject', '')}"
        if not extracted_question_text:
            q_str += f" {q.get('reference_answer', '')}"
        corpus.append(q_str)

    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(corpus + [query_text])
        query_vec = tfidf_matrix[-1]
        bank_vecs = tfidf_matrix[:-1]
        sims = cosine_similarity(query_vec, bank_vecs).flatten()

        candidates = []
        for idx, score in enumerate(sims):
            q = questions_bank[idx]
            candidates.append({
                "question_id": q["question_id"],
                "subject": q["subject"],
                "question": q["question"],
                "similarity": round(float(score), 4),
                "record": q
            })

        candidates.sort(key=lambda x: x["similarity"], reverse=True)
        best = candidates[0]

        if best["similarity"] >= match_threshold:
            return {
                "matched": True,
                "question_record": best["record"],
                "match_method": "Fallback TF-IDF Similarity",
                "confidence": best["similarity"],
                "requires_faculty_confirmation": best["similarity"] < 0.70 or not extracted_question_id,
                "candidates": candidates[:3],
                "message": (
                    f"Question ID was unavailable/unmatched. Predicted {best['question_id']} "
                    f"('{best['question']}') via TF-IDF Cosine Similarity ({best['similarity']*100:.1f}%). "
                    "Please verify selection."
                )
            }
        else:
            return {
                "matched": False,
                "question_record": best["record"],
                "match_method": "Low-Confidence Fallback",
                "confidence": best["similarity"],
                "requires_faculty_confirmation": True,
                "candidates": candidates[:3],
                "message": (
                    f"Uncertain question match (highest similarity: {best['question_id']} at {best['similarity']*100:.1f}%). "
                    "Faculty must confirm or select the correct question before grading."
                )
            }
    except Exception as e:
        return {
            "matched": False,
            "question_record": None,
            "match_method": "Unmatched",
            "confidence": 0.0,
            "requires_faculty_confirmation": True,
            "candidates": [],
            "message": f"Fallback question matching error: {str(e)}. Please select question manually."
        }


def _compute_question_text_similarity(text_a: str, text_b: str) -> float:
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit_transform([text_a.lower(), text_b.lower()])
        sim = cosine_similarity(vec[0:1], vec[1:2])[0][0]
        return float(sim)
    except Exception:
        return 0.0
