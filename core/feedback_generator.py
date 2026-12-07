"""
Personalized & Explainable Feedback Generation Module.
Generates structured, actionable feedback directly from the actual rubric concept results
and student answer — never producing generic boilerplate or inventing concepts outside the rubric.
"""
from typing import Dict, Any, List


def generate_personalized_feedback(
    question_record: Dict[str, Any],
    student_answer: str,
    concept_results: List[Dict[str, Any]],
    preliminary_marks: float,
    maximum_marks: float,
    answer_relevance: str
) -> Dict[str, Any]:
    """
    Generates comprehensive feedback containing:
    1. summary_paragraph (main readable feedback text)
    2. strengths (what the student did well)
    3. covered_concepts (list of concepts correctly covered)
    4. missing_concepts (list of concepts missing or partially covered)
    5. improvement_suggestions (actionable advice based on missing rubric items)
    6. model_improvement_suggestion (concise synthesis referencing the faculty reference answer)
    """
    q_text = question_record.get("question", "the question")
    subject = question_record.get("subject", "this topic")
    ref_answer = question_record.get("reference_answer", "")

    covered = [c["expected_concept"] for c in concept_results if c["status"] == "Covered"]
    partial = [c["expected_concept"] for c in concept_results if c["status"] in ("Partially Covered", "Faculty Review Required")]
    missing = [c["expected_concept"] for c in concept_results if c["status"] == "Missing"]

    if not student_answer or not student_answer.strip():
        msg = (
            f"No valid answer text was detected for {question_record.get('question_id', '')} ({q_text}). "
            f"A complete answer should cover: {', '.join(c['expected_concept'] for c in concept_results)}."
        )
        return {
            "summary_paragraph": msg,
            "strengths": "No concepts could be evaluated from an empty response.",
            "covered_concepts": [],
            "partial_concepts": [],
            "missing_concepts": [c["expected_concept"] for c in concept_results],
            "improvement_suggestions": f"Provide an explanation addressing {', '.join(c['expected_concept'] for c in concept_results)}.",
            "model_improvement_suggestion": f"Reference Definition: {ref_answer}"
        }

    # Handle completely irrelevant / off-topic answers
    if answer_relevance == "Irrelevant" or (preliminary_marks == 0 and len(covered) == 0):
        all_expected = [c["expected_concept"] for c in concept_results]
        summary = (
            f"Your response does not address the core requirements of the question '{q_text}'. "
            f"None of the expected rubric concepts ({', '.join(all_expected)}) were identified in the context of {subject}. "
            f"To earn marks, focus directly on explaining {', '.join(all_expected[:3])} and how they relate to {q_text.rstrip('?').lower()}."
        )
        return {
            "summary_paragraph": summary,
            "strengths": "The submitted statement is grammatically readable, but off-topic for the assigned question.",
            "covered_concepts": covered,
            "partial_concepts": partial,
            "missing_concepts": all_expected,
            "improvement_suggestions": f"Revise your answer to explicitly include {', '.join(all_expected)}.",
            "model_improvement_suggestion": f"Model Reference Answer: \"{ref_answer}\""
        }

    # Build strengths statement
    if len(covered) == len(concept_results):
        strengths = (
            f"Excellent, comprehensive answer! You accurately addressed all {len(covered)} expected rubric concepts: "
            f"{', '.join(covered)}."
        )
    elif len(covered) >= 3:
        strengths = (
            f"Your answer correctly explains key aspects of the topic, specifically covering "
            f"{_format_concept_list(covered)}."
        )
    elif len(covered) >= 1:
        strengths = (
            f"Your answer makes a valid start by mentioning {_format_concept_list(covered)}."
        )
    else:
        strengths = "Your answer touches upon the general subject area but lacks specific rubric concepts."

    # Build missing & improvement statements
    unmet = partial + missing
    if not unmet:
        improvement = "No major concepts are missing. Your definition aligns closely with the faculty reference answer."
        summary = (
            f"{strengths} Your explanation is clear, complete, and meets full rubric expectations "
            f"({preliminary_marks:g}/{maximum_marks:g} marks)."
        )
    else:
        missing_str = _format_concept_list(unmet)
        improvement = (
            f"To make your answer complete and achieve full marks, explicitly incorporate "
            f"{missing_str} into your explanation."
        )
        summary = (
            f"{strengths} However, you have not explicitly mentioned {missing_str}. "
            f"Include {'these concepts' if len(unmet) > 1 else 'this concept'} to make the definition more complete."
        )

    model_suggestion = f"Compare with Faculty Reference: \"{ref_answer}\""

    return {
        "summary_paragraph": summary,
        "strengths": strengths,
        "covered_concepts": covered,
        "partial_concepts": partial,
        "missing_concepts": missing,
        "improvement_suggestions": improvement,
        "model_improvement_suggestion": model_suggestion
    }


def _format_concept_list(items: List[str]) -> str:
    """Formats a list of concept names into natural prose ('A, B, and C')."""
    cleaned = [i.strip() for i in items if i.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return f"'{cleaned[0]}'"
    if len(cleaned) == 2:
        return f"'{cleaned[0]}' and '{cleaned[1]}'"
    return ", ".join(f"'{x}'" for x in cleaned[:-1]) + f", and '{cleaned[-1]}'"
