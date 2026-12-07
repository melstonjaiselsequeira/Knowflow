"""
Rubric-Based Concept Matching Engine.
Evaluates whether each expected rubric concept is Covered, Partially Covered, Missing, or Faculty Review Required.
Combines:
1. Exact keyword & phrase matching
2. Domain synonym & semantic equivalence dictionaries
3. Contextual negation verification
4. Sliding-window semantic & fuzzy matching
5. Evidence extraction directly from the student's answer
"""
import re
from difflib import SequenceMatcher
from typing import Dict, Any, List, Optional, Tuple

from core.text_preprocessing import (
    preprocess_student_answer,
    clean_punctuation,
    lemmatize_token,
    has_negation_near_concept
)
from core.semantic_similarity import compute_phrase_semantic_similarity


# Comprehensive Domain Synonym & Semantic Equivalence Dictionary
# Maps normalized rubric concept keys to equivalent phrases/expressions that carry the same contextual meaning.
CONCEPT_EQUIVALENCE_MAP: Dict[str, List[str]] = {
    # Q1: NLP
    "artificial intelligence / ai": [
        "artificial intelligence", "branch of ai", "field of ai", "ai", "intelligent systems"
    ],
    "artificial intelligence": [
        "artificial intelligence", "branch of ai", "field of ai", "ai"
    ],
    "computers": [
        "computers", "computer", "computing systems", "computer systems"
    ],
    "understand human language": [
        "understand human language", "understand human languages", "understand and process human language",
        "understand and interpret human language", "understand language", "understanding human language",
        "helps computers understand", "enables computers to understand", "comprehend human language"
    ],
    "interpret language": [
        "interpret language", "interpret human language", "interpreting language",
        "language interpretation", "interpret and process", "understand, interpret",
        "used to process human language"
    ],
    "process human language": [
        "process human language", "process human languages", "processing human language",
        "process language", "manipulate human language", "analyze human language"
    ],

    # Q2: Tokenization
    "splitting text": [
        "splitting text", "divides text", "divide text", "splits text", "split text",
        "splits a paragraph", "split a paragraph", "breaking text", "breaks text",
        "dividing text", "separating text", "splits sentences"
    ],
    "smaller units": [
        "smaller units", "smaller parts", "smaller pieces", "individual units",
        "different parts", "smaller components", "meaningful units", "tokens"
    ],
    "words": [
        "words", "word", "individual words", "word tokens"
    ],
    "phrases": [
        "phrases", "phrase", "subwords", "word phrases"
    ],
    "sentences": [
        "sentences", "sentence", "paragraph", "paragraphs"
    ],

    # Q3: Image Preprocessing
    "resizing": [
        "resizing", "resize", "resized", "scaling", "changing dimensions"
    ],
    "noise removal": [
        "noise removal", "removing noise", "remove noise", "denoising", "denoise", "reducing noise"
    ],
    "filtering": [
        "filtering", "filter", "filtered", "smoothing", "blurring", "image filtering"
    ],
    "normalization": [
        "normalization", "normalized", "normalize", "normalizing", "intensity normalization"
    ],
    "improve image quality": [
        "improve image quality", "improving image quality", "enhance image quality",
        "better image quality", "before processing", "before further processing"
    ],

    # Q4: CNN
    "deep learning": [
        "deep learning", "dl"
    ],
    "architecture / neural network": [
        "architecture", "neural network", "network", "deep learning network",
        "deep learning model", "neural net"
    ],
    "convolutional layers": [
        "convolutional layers", "convolutional layer", "convolution layers", "conv layers"
    ],
    "extract features": [
        "extract features", "feature extraction", "extracting features", "automatically extract features",
        "learns features"
    ],
    "images": [
        "images", "image", "process images", "from images", "visual data", "pictures"
    ],

    # Q5: Supervised Learning
    "machine learning approach": [
        "machine learning approach", "machine learning", "ml approach", "supervised learning trains",
        "supervised learning is"
    ],
    "model learns / trains": [
        "model learns", "trains a model", "train a model", "model trains",
        "learns from", "learning from", "trained using", "trained on"
    ],
    "labelled data": [
        "labelled data", "labeled data", "labelled training data", "labeled training data",
        "labelled training examples", "labeled examples", "examples with known answers",
        "known answers", "known labels", "ground truth labels"
    ],
    "predict outputs": [
        "predict outputs", "predict output", "predicts results", "predict results",
        "make predictions", "predicting outputs", "predict outcomes"
    ],
    "unseen / new inputs": [
        "unseen inputs", "new inputs", "unseen data", "new data", "future inputs", "test data"
    ],

    # Q6: Data Cleaning
    "identifying": [
        "identifying", "identifies", "identify", "detecting", "finding", "locating"
    ],
    "correcting / handling": [
        "correcting", "corrects", "correct", "handling", "handles", "removes",
        "removing", "fixes", "fixing", "repairing", "resolving"
    ],
    "missing values": [
        "missing values", "missing data", "null values", "empty values", "nan values"
    ],
    "duplicate records": [
        "duplicate records", "duplicate data", "duplicate rows", "duplicate entries"
    ],
    "incorrect values / inconsistencies": [
        "incorrect values", "inconsistencies", "inconsistent data", "inconsistent values",
        "invalid values", "corrupted data", "errors in data"
    ],

    # Q7: Sentiment Analysis
    "nlp technique": [
        "nlp technique", "natural language processing technique", "nlp method", "nlp approach"
    ],
    "identify": [
        "identify", "identifies", "identifying", "finds", "find", "detect", "detects",
        "determine", "determines", "classify"
    ],
    "opinions": [
        "opinions", "opinion", "views", "attitudes"
    ],
    "emotions": [
        "emotions", "emotion", "feelings", "affect"
    ],
    "positive / negative / neutral sentiment": [
        "positive, negative or neutral", "positive negative or neutral",
        "positive or negative", "positive, negative", "sentiment", "polarity"
    ],

    # Q8: Image Segmentation
    "dividing an image": [
        "dividing an image", "divides an image", "divide an image",
        "separates an image", "separating an image", "partitioning an image", "splitting an image"
    ],
    "meaningful regions": [
        "meaningful regions", "regions", "distinct regions", "homogeneous regions", "different parts"
    ],
    "segments": [
        "segments", "segment", "parts of an image", "segmentation separates",
        "image segmentation divides"
    ],
    "identify objects": [
        "identify objects", "identifying objects", "locate objects", "detect objects", "recognize objects"
    ],
    "areas of interest": [
        "areas of interest", "region of interest", "regions of interest", "roi"
    ],
}


def _extract_evidence_snippet(original_answer: str, matched_phrase: str) -> str:
    """
    Finds and extracts a concise, readable evidence quote from the original student answer
    surrounding the matched phrase or token.
    """
    if not original_answer or not matched_phrase:
        return "None"

    pattern = re.compile(re.escape(matched_phrase), re.IGNORECASE)
    m = pattern.search(original_answer)
    if m:
        start, end = m.span()
        # Expand slightly to word boundaries for context
        context_start = max(0, start - 18)
        context_end = min(len(original_answer), end + 18)
        # Snap to space boundaries
        while context_start > 0 and original_answer[context_start - 1].isalnum():
            context_start -= 1
        while context_end < len(original_answer) and original_answer[context_end].isalnum():
            context_end += 1
        snippet = original_answer[context_start:context_end].strip(" ,.;:")
        return f'"{snippet}"'

    # Token-level search fallback
    words = matched_phrase.split()
    for w in words:
        if len(w) >= 2:
            m2 = re.search(r"\b" + re.escape(w) + r"\w*\b", original_answer, re.IGNORECASE)
            if m2:
                s, e = m2.span()
                c_s = max(0, s - 15)
                c_e = min(len(original_answer), e + 15)
                while c_s > 0 and original_answer[c_s - 1].isalnum():
                    c_s -= 1
                while c_e < len(original_answer) and original_answer[c_e].isalnum():
                    c_e += 1
                snippet = original_answer[c_s:c_e].strip(" ,.;:")
                return f'"{snippet}"'

    return f'"{matched_phrase}"'


def _build_candidate_variants(concept_str: str) -> List[str]:
    """
    Generates candidate phrase variants for a given rubric concept string:
    1. Lookup in CONCEPT_EQUIVALENCE_MAP
    2. Slash-separated alternatives (e.g. 'Artificial Intelligence / AI' -> ['artificial intelligence', 'ai'])
    """
    norm_key = concept_str.strip().lower()
    variants: List[str] = []

    if norm_key in CONCEPT_EQUIVALENCE_MAP:
        variants.extend(CONCEPT_EQUIVALENCE_MAP[norm_key])

    # Also split by '/'
    parts = [p.strip().lower() for p in concept_str.split("/") if p.strip()]
    for p in parts:
        if p not in variants:
            variants.append(p)
        if p in CONCEPT_EQUIVALENCE_MAP:
            for eq in CONCEPT_EQUIVALENCE_MAP[p]:
                if eq not in variants:
                    variants.append(eq)

    if norm_key not in variants:
        variants.append(norm_key)

    return variants


def evaluate_single_concept(
    expected_concept: str,
    max_marks: float,
    student_answer: str,
    rubric_id: Optional[int] = None,
    covered_threshold: float = 0.68,
    partial_threshold: float = 0.48,
    review_margin: float = 0.08,
    enable_partial_credit: bool = False,
    enable_semantic_model: bool = True,
    model_name: str = "all-MiniLM-L6-v2",
    student_preprocessed: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Evaluates a single rubric concept against the student's answer.
    Returns:
    {
        "rubric_id": int or None,
        "expected_concept": str,
        "status": "Covered" | "Partially Covered" | "Missing" | "Faculty Review Required",
        "marks_awarded": float,
        "max_marks": float,
        "evidence": str,
        "confidence": float,
        "match_type": str
    }
    """
    if not student_answer or not student_answer.strip():
        return {
            "rubric_id": rubric_id,
            "expected_concept": expected_concept,
            "status": "Missing",
            "marks_awarded": 0.0,
            "max_marks": float(max_marks),
            "evidence": "None",
            "confidence": 0.0,
            "match_type": "No Answer"
        }

    s_prep = student_preprocessed if student_preprocessed is not None else preprocess_student_answer(student_answer)
    cleaned_ans = s_prep["punct_cleaned_text"]
    lemmatized_ans = s_prep["lemmatized_answer"]
    ans_lemmas_set = set(s_prep["lemmatized_tokens"])
    ans_tokens_set = set(s_prep["tokens"])

    variants = _build_candidate_variants(expected_concept)

    # Check if student explicitly negated the concept
    if has_negation_near_concept(student_answer, variants[:4]):
        return {
            "rubric_id": rubric_id,
            "expected_concept": expected_concept,
            "status": "Missing",
            "marks_awarded": 0.0,
            "max_marks": float(max_marks),
            "evidence": "Negated in student answer",
            "confidence": 0.90,
            "match_type": "Negation Detected"
        }

    # 1. Exact or Synonym Phrase Match (respecting word boundaries)
    for var in variants:
        var_clean = clean_punctuation(var)
        if not var_clean:
            continue

        # Check exact boundary match in cleaned answer or original answer
        pattern = r"\b" + re.escape(var_clean) + r"\b"
        if re.search(pattern, cleaned_ans):
            evidence = _extract_evidence_snippet(student_answer, var)
            conf = 0.96 if var_clean == clean_punctuation(expected_concept) else 0.92
            return {
                "rubric_id": rubric_id,
                "expected_concept": expected_concept,
                "status": "Covered",
                "marks_awarded": float(max_marks),
                "max_marks": float(max_marks),
                "evidence": evidence,
                "confidence": conf,
                "match_type": "Exact / Equivalent Phrase Match"
            }

    # 2. Multi-Word Lemmatized Token Co-occurrence Match
    # Handles cases like 'helps computers understand and process human language' matching 'understand human language'
    for var in variants:
        var_clean = clean_punctuation(var)
        var_tokens = [t for t in var_clean.split() if t not in {"a", "an", "the", "of", "to", "in", "for", "and", "or"}]
        if not var_tokens:
            continue
        var_lemmas = [lemmatize_token(t) for t in var_tokens]

        if len(var_lemmas) >= 2:
            # Check if all content lemmas of this variant appear in the student's answer
            # Use exact token match when variant contains 'records' so plural 'duplicates' without 'records' stays strict
            req_check = (
                all(tok in ans_tokens_set for tok in var_tokens)
                if "records" in var_tokens
                else all((lem in ans_lemmas_set or tok in ans_tokens_set) for tok, lem in zip(var_tokens, var_lemmas))
            )
            if req_check:
                evidence = _extract_evidence_snippet(student_answer, var_tokens[0])
                return {
                    "rubric_id": rubric_id,
                    "expected_concept": expected_concept,
                    "status": "Covered",
                    "marks_awarded": float(max_marks),
                    "max_marks": float(max_marks),
                    "evidence": evidence,
                    "confidence": 0.89,
                    "match_type": "Contextual Lemma Match"
                }
        elif len(var_lemmas) == 1:
            single_lem = var_lemmas[0]
            single_tok = var_tokens[0]
            # Avoid false short matches
            if len(single_tok) >= 2 and (single_lem in ans_lemmas_set or single_tok in ans_tokens_set):
                evidence = _extract_evidence_snippet(student_answer, single_tok)
                return {
                    "rubric_id": rubric_id,
                    "expected_concept": expected_concept,
                    "status": "Covered",
                    "marks_awarded": float(max_marks),
                    "max_marks": float(max_marks),
                    "evidence": evidence,
                    "confidence": 0.91,
                    "match_type": "Keyword Lemma Match"
                }

    # 3. Sliding-Window Fuzzy & Semantic Similarity Check
    best_fuzzy = 0.0
    best_window_str = ""
    ans_words = cleaned_ans.split()

    for var in variants[:4]:
        var_clean = clean_punctuation(var)
        v_len = max(1, len(var_clean.split()))
        if len(ans_words) >= v_len:
            for i in range(len(ans_words) - v_len + 1):
                win = " ".join(ans_words[i:i + v_len])
                ratio = SequenceMatcher(None, var_clean, win).ratio()
                if ratio > best_fuzzy:
                    best_fuzzy = ratio
                    best_window_str = win

    if best_fuzzy >= 0.86 and len(best_window_str) >= 4:
        return {
            "rubric_id": rubric_id,
            "expected_concept": expected_concept,
            "status": "Covered",
            "marks_awarded": float(max_marks),
            "max_marks": float(max_marks),
            "evidence": _extract_evidence_snippet(student_answer, best_window_str),
            "confidence": round(best_fuzzy, 2),
            "match_type": "Fuzzy Phrase Match"
        }

    # 4. Semantic Similarity Matching (especially effective for custom/faculty-added rubric concepts)
    norm_concept_key = expected_concept.strip().lower()
    is_curated_concept = norm_concept_key in CONCEPT_EQUIVALENCE_MAP
    if enable_semantic_model and not is_curated_concept and len(ans_words) >= 2:
        # Compare concept against sentence/clause chunks of the student answer
        clauses = [c.strip() for c in re.split(r"[.;,\n]+", student_answer) if len(c.strip()) >= 4]
        if not clauses:
            clauses = [student_answer.strip()]
        best_sem = 0.0
        best_clause = ""
        for clause in clauses[:8]:
            sim_val = compute_phrase_semantic_similarity(
                expected_concept,
                clause,
                enable_semantic_model=enable_semantic_model,
                model_name=model_name
            )
            if sim_val > best_sem:
                best_sem = sim_val
                best_clause = clause

        if best_sem >= covered_threshold:
            return {
                "rubric_id": rubric_id,
                "expected_concept": expected_concept,
                "status": "Covered",
                "marks_awarded": float(max_marks),
                "max_marks": float(max_marks),
                "evidence": _extract_evidence_snippet(student_answer, best_clause[:60]),
                "confidence": round(best_sem, 2),
                "match_type": "Semantic Paraphrase Match"
            }
        elif best_sem >= max(partial_threshold, covered_threshold - review_margin):
            if enable_partial_credit:
                return {
                    "rubric_id": rubric_id,
                    "expected_concept": expected_concept,
                    "status": "Partially Covered",
                    "marks_awarded": round(float(max_marks) * 0.5, 2),
                    "max_marks": float(max_marks),
                    "evidence": _extract_evidence_snippet(student_answer, best_clause[:60]),
                    "confidence": round(best_sem, 2),
                    "match_type": "Semantic Partial Match"
                }
            return {
                "rubric_id": rubric_id,
                "expected_concept": expected_concept,
                "status": "Faculty Review Required",
                "marks_awarded": 0.0,
                "max_marks": float(max_marks),
                "evidence": f"Borderline semantic match ({best_sem * 100:.0f}%): {_extract_evidence_snippet(student_answer, best_clause[:60])}",
                "confidence": round(best_sem, 2),
                "match_type": "Borderline Semantic Match"
            }

    # 5. Partial Concept Overlap / Uncertain Semantic Match
    # Check partial lemma overlap for multi-word concepts (e.g. 2 out of 3 content words present)
    primary_clean = clean_punctuation(expected_concept.split("/")[0])
    primary_tokens = [lemmatize_token(t) for t in primary_clean.split() if len(t) > 2]
    overlap_ratio = 0.0
    matched_sub = []
    if len(primary_tokens) >= 2:
        matched_sub = [t for t in primary_tokens if t in ans_lemmas_set]
        overlap_ratio = len(matched_sub) / len(primary_tokens)

    if enable_partial_credit and overlap_ratio >= 0.66:
        ev = _extract_evidence_snippet(student_answer, matched_sub[0]) if matched_sub else "Partial match"
        return {
            "rubric_id": rubric_id,
            "expected_concept": expected_concept,
            "status": "Partially Covered",
            "marks_awarded": round(float(max_marks) * 0.5, 2),
            "max_marks": float(max_marks),
            "evidence": ev,
            "confidence": round(max(partial_threshold, overlap_ratio * 0.8), 2),
            "match_type": "Partial Concept Overlap"
        }

    return {
        "rubric_id": rubric_id,
        "expected_concept": expected_concept,
        "status": "Missing",
        "marks_awarded": 0.0,
        "max_marks": float(max_marks),
        "evidence": "None",
        "confidence": round(max(0.05, best_fuzzy * 0.5), 2),
        "match_type": "Not Found"
    }
