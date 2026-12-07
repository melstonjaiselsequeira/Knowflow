"""
Multi-Method Answer Comparison & Semantic Similarity Engine.
Implements:
- Method 1: TF-IDF Vectorization & Cosine Similarity (word + character n-grams)
- Method 2: Lemmatized & Synonym-Normalized Cosine Similarity
- Method 3: Pretrained Sentence Transformer Semantic Similarity (with offline fallback mode)
"""
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import logger, DEFAULT_SETTINGS
from core.text_preprocessing import preprocess_student_answer, clean_punctuation

# Module-level singleton cache for SentenceTransformer
_SEMANTIC_MODEL = None
_SEMANTIC_MODELS_FAILED: set = set()
_SEMANTIC_MODEL_NAME_LOADED = None

# Canonical domain equivalence canonicalization map for semantic vector enhancement
CANONICAL_SYNONYM_REPLACEMENTS: List[Tuple[str, str]] = [
    ("artificial intelligence", "ai"),
    ("natural language processing", "nlp"),
    ("convolutional neural network", "cnn"),
    ("enables computers to understand", "helps computers understand"),
    ("helps computers understand", "understand human language"),
    ("enables computers", "helps computers"),
    ("human languages", "human language"),
    ("divides text into", "splitting text into"),
    ("splits a paragraph into", "splitting text into"),
    ("splits text into", "splitting text into"),
    ("splits sentences into", "splitting text into"),
    ("removing noise", "noise removal"),
    ("remove noise", "noise removal"),
    ("resized", "resizing"),
    ("normalized", "normalization"),
    ("deep learning network", "deep learning architecture neural network"),
    ("deep learning model", "deep learning architecture neural network"),
    ("trains a model", "model learns trains"),
    ("learns from examples", "model learns trains"),
    ("examples with known answers", "labelled data"),
    ("labelled training data", "labelled data"),
    ("labeled training data", "labelled data"),
    ("labeled data", "labelled data"),
    ("labelled training examples", "labelled data"),
    ("predicts results", "predict outputs"),
    ("new inputs", "unseen inputs"),
    ("identifies and corrects", "identifying correcting"),
    ("removes duplicate records", "correcting duplicate records"),
    ("duplicates", "duplicate records"),
    ("fixes incorrect values", "correcting incorrect values"),
    ("inconsistent data", "incorrect values inconsistencies"),
    ("finds whether", "identify"),
    ("identifies opinions", "identify opinions"),
    ("positive or negative opinion", "opinions positive negative sentiment"),
    ("divides an image", "dividing an image"),
    ("separates an image", "dividing an image"),
    ("different parts", "segments"),
]


def get_semantic_model(model_name: str = "all-MiniLM-L6-v2", enable_model: bool = True):
    """
    Loads and caches the lightweight pretrained SentenceTransformer model.
    Tries local cache first for fast offline-safe startup, then falls back to online download.
    Gracefully returns None if disabled, offline without cache, or unavailable.
    """
    global _SEMANTIC_MODEL, _SEMANTIC_MODELS_FAILED, _SEMANTIC_MODEL_NAME_LOADED
    if not enable_model:
        return None
    if _SEMANTIC_MODEL is not None and _SEMANTIC_MODEL_NAME_LOADED == model_name:
        return _SEMANTIC_MODEL
    if model_name in _SEMANTIC_MODELS_FAILED:
        return None

    try:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading SentenceTransformer model: {model_name}...")
        try:
            _SEMANTIC_MODEL = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:
            _SEMANTIC_MODEL = SentenceTransformer(model_name, device="cpu")
        _SEMANTIC_MODEL_NAME_LOADED = model_name
        logger.info("SentenceTransformer loaded successfully.")
        return _SEMANTIC_MODEL
    except Exception as e:
        _SEMANTIC_MODELS_FAILED.add(model_name)
        logger.warning(f"SentenceTransformer unavailable or offline ({e}). Activating enhanced TF-IDF + Synonym semantic fallback.")
        return None


def _canonicalize_text(text: str) -> str:
    """Applies domain synonym normalization to recognize semantically equivalent academic phrases."""
    cleaned = clean_punctuation(text)
    for src, target in CANONICAL_SYNONYM_REPLACEMENTS:
        if src in cleaned:
            cleaned = cleaned.replace(src, f"{src} {target}")
    return cleaned


def compute_tfidf_cosine_similarity(student_answer: str, reference_answer: str) -> float:
    """
    Method 1 & 2: Calculates TF-IDF Cosine Similarity between the student answer and faculty reference answer.
    Combines word-level n-gram TF-IDF and lemmatized token TF-IDF for robust lexical comparison.
    """
    if not student_answer or not reference_answer:
        return 0.0
    if not student_answer.strip() or not reference_answer.strip():
        return 0.0

    try:
        s_prep = preprocess_student_answer(student_answer)
        r_prep = preprocess_student_answer(reference_answer)

        s_lemma = s_prep["lemmatized_answer"] or s_prep["punct_cleaned_text"]
        r_lemma = r_prep["lemmatized_answer"] or r_prep["punct_cleaned_text"]

        if not s_lemma or not r_lemma:
            return 0.0

        # Word & bigram TF-IDF on lemmatized text
        vec_word = TfidfVectorizer(ngram_range=(1, 2))
        mat_word = vec_word.fit_transform([s_lemma, r_lemma])
        sim_word = float(cosine_similarity(mat_word[0:1], mat_word[1:2])[0][0])

        # Character n-gram TF-IDF captures morphological overlap (e.g. normalize/normalization)
        vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        mat_char = vec_char.fit_transform([s_prep["punct_cleaned_text"], r_prep["punct_cleaned_text"]])
        sim_char = float(cosine_similarity(mat_char[0:1], mat_char[1:2])[0][0])

        combined_tfidf = 0.65 * sim_word + 0.35 * sim_char
        return round(min(1.0, max(0.0, combined_tfidf)), 4)
    except Exception as e:
        logger.warning(f"TF-IDF similarity error: {e}")
        return 0.0


def compute_semantic_similarity(
    student_answer: str,
    reference_answer: str,
    enable_semantic_model: bool = True,
    model_name: str = "all-MiniLM-L6-v2"
) -> Tuple[float, str]:
    """
    Method 3: Computes semantic similarity between student answer and reference answer.
    Uses SentenceTransformer embeddings when available; falls back to Synonym-Canonicalized
    Lemmatized + Character N-Gram Semantic Approximation when offline.
    Returns (similarity_score, engine_mode_description).
    """
    if not student_answer or not reference_answer:
        return 0.0, "Empty Input"
    if not student_answer.strip() or not reference_answer.strip():
        return 0.0, "Empty Input"

    model = get_semantic_model(model_name=model_name, enable_model=enable_semantic_model)
    if model is not None:
        try:
            embeddings = model.encode([student_answer.strip(), reference_answer.strip()], convert_to_numpy=True)
            sim = float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])
            return round(min(1.0, max(0.0, sim)), 4), f"SentenceTransformer ({model_name})"
        except Exception as e:
            logger.warning(f"SentenceTransformer encode failed ({e}), using semantic fallback.")

    # Fallback mode: Synonym-Expanded Canonical TF-IDF + Lemmatized Concept Overlap
    try:
        s_can = _canonicalize_text(student_answer)
        r_can = _canonicalize_text(reference_answer)

        s_prep = preprocess_student_answer(s_can)
        r_prep = preprocess_student_answer(r_can)

        s_text = s_prep["lemmatized_answer"]
        r_text = r_prep["lemmatized_answer"]

        vec_word = TfidfVectorizer(ngram_range=(1, 2))
        mat_word = vec_word.fit_transform([s_text, r_text])
        word_sim = float(cosine_similarity(mat_word[0:1], mat_word[1:2])[0][0])

        vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        mat_char = vec_char.fit_transform([s_can, r_can])
        char_sim = float(cosine_similarity(mat_char[0:1], mat_char[1:2])[0][0])

        # Jaccard/Recall overlap on lemmatized domain tokens
        s_set = set(s_prep["lemmatized_tokens"])
        r_set = set(r_prep["lemmatized_tokens"])
        recall_sim = len(s_set & r_set) / max(1, len(r_set))

        fallback_score = 0.40 * word_sim + 0.30 * char_sim + 0.30 * recall_sim
        return round(min(1.0, max(0.0, fallback_score)), 4), "Hybrid Synonym-Semantic Fallback (Offline CPU Mode)"
    except Exception as e:
        logger.warning(f"Semantic fallback error: {e}")
        return 0.0, "Fallback Error"


def compute_phrase_semantic_similarity(
    phrase_a: str,
    phrase_b: str,
    enable_semantic_model: bool = True,
    model_name: str = "all-MiniLM-L6-v2"
) -> float:
    """Computes semantic similarity between two short phrases or a concept and a text window."""
    score, _ = compute_semantic_similarity(
        phrase_a, phrase_b,
        enable_semantic_model=enable_semantic_model,
        model_name=model_name
    )
    return score


def compare_answers(
    student_answer: str,
    reference_answer: str,
    enable_semantic_model: bool = True,
    model_name: str = "all-MiniLM-L6-v2"
) -> Dict[str, Any]:
    """
    Executes multi-method comparison between student answer and reference answer.
    Returns TF-IDF similarity, semantic similarity, matching keywords, and engine status.
    """
    s_prep = preprocess_student_answer(student_answer)
    r_prep = preprocess_student_answer(reference_answer)

    tfidf_sim = compute_tfidf_cosine_similarity(student_answer, reference_answer)
    sem_sim, sem_engine = compute_semantic_similarity(
        student_answer,
        reference_answer,
        enable_semantic_model=enable_semantic_model,
        model_name=model_name
    )

    # Identify matching keywords between student and reference answer
    r_lemmas = set(r_prep["lemmatized_tokens"])
    matching_keywords = []
    for tok, lem in zip(s_prep["filtered_tokens"], s_prep["lemmatized_tokens"]):
        if lem in r_lemmas and tok not in matching_keywords:
            matching_keywords.append(tok)

    combined_sim = round(0.40 * tfidf_sim + 0.60 * sem_sim, 4)

    return {
        "tfidf_similarity": tfidf_sim,
        "semantic_similarity": sem_sim,
        "combined_similarity": combined_sim,
        "semantic_engine": sem_engine,
        "matching_keywords": matching_keywords,
        "student_preprocessed": s_prep,
        "reference_preprocessed": r_prep
    }
