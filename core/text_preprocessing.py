"""
NLP Preprocessing Pipeline for Student Assignment Evaluation.
Performs:
- Lowercasing
- Whitespace normalization
- Unnecessary punctuation removal (while preserving technical acronyms/terms)
- Tokenization (NLTK with deterministic regex fallback if offline)
- Stopword removal while strictly preserving negation words ('not', 'no', 'never', 'neither', 'nor', 'without')
- Lemmatization (NLTK WordNetLemmatizer with morphological rule fallback)
- Important keyword & technical phrase extraction
"""
import re
from typing import Dict, Any, List, Set

from config import logger

# Negation words that MUST NEVER be removed as stopwords
NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nor", "none", "nobody", "nothing",
    "nowhere", "without", "cannot", "cant", "dont", "doesnt", "didnt",
    "isnt", "arent", "wasnt", "werent", "wont", "wouldnt", "shouldnt", "couldnt"
}

# Important technical terms & short domain tokens to preserve
IMPORTANT_DOMAIN_TERMS: Set[str] = {
    "ai", "nlp", "cnn", "ml", "dl", "cv", "ocr", "ann", "rnn", "lstm",
    "data", "model", "text", "image", "images", "language", "languages",
    "computers", "computer", "human", "words", "phrases", "sentences",
    "tokens", "tokenization", "splitting", "smaller", "units", "resizing",
    "noise", "removal", "filtering", "normalization", "quality", "deep",
    "learning", "neural", "network", "convolutional", "layers", "extract",
    "features", "supervised", "labelled", "labeled", "training", "predict",
    "outputs", "unseen", "inputs", "cleaning", "missing", "values",
    "duplicate", "duplicates", "records", "incorrect", "inconsistencies",
    "inconsistent", "sentiment", "opinions", "emotions", "positive",
    "negative", "neutral", "segmentation", "dividing", "meaningful",
    "regions", "segments", "objects", "areas", "interest", "understand",
    "interpret", "process", "identifying", "identify", "correcting", "handling"
}

# Built-in English stopwords (excluding negations and domain words)
DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "can", "will", "just", "should",
    "now", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "this", "that", "these",
    "those", "am", "it", "its", "as", "which", "who", "whom", "what", "their",
    "them", "they", "we", "us", "our", "you", "your", "he", "him", "his",
    "she", "her"
}

# Multi-word technical phrases to detect and preserve
TECHNICAL_PHRASES: List[str] = [
    "natural language processing",
    "artificial intelligence",
    "human language",
    "human languages",
    "understand human language",
    "interpret language",
    "process human language",
    "splitting text",
    "smaller units",
    "image preprocessing",
    "noise removal",
    "removing noise",
    "improve image quality",
    "convolutional neural network",
    "deep learning",
    "neural network",
    "convolutional layers",
    "extract features",
    "supervised learning",
    "machine learning",
    "labelled data",
    "labeled data",
    "training data",
    "predict outputs",
    "unseen inputs",
    "new inputs",
    "data cleaning",
    "missing values",
    "duplicate records",
    "incorrect values",
    "sentiment analysis",
    "nlp technique",
    "image segmentation",
    "dividing an image",
    "meaningful regions",
    "identify objects",
    "areas of interest"
]

# Rule-based lemmatization dictionary for domain consistency & offline resilience
DOMAIN_LEMMA_MAP: Dict[str, str] = {
    "computers": "computer",
    "languages": "language",
    "words": "word",
    "phrases": "phrase",
    "sentences": "sentence",
    "units": "unit",
    "images": "image",
    "layers": "layer",
    "features": "feature",
    "outputs": "output",
    "inputs": "input",
    "values": "value",
    "records": "record",
    "inconsistencies": "inconsistency",
    "opinions": "opinion",
    "emotions": "emotion",
    "regions": "region",
    "segments": "segment",
    "objects": "object",
    "areas": "area",
    "examples": "example",
    "answers": "answer",
    "results": "result",
    "enables": "enable",
    "helps": "help",
    "divides": "divide",
    "splits": "split",
    "splitting": "split",
    "dividing": "divide",
    "removing": "remove",
    "resizing": "resize",
    "resized": "resize",
    "filtering": "filter",
    "filtered": "filter",
    "normalized": "normalize",
    "normalizing": "normalize",
    "trains": "train",
    "training": "train",
    "trained": "train",
    "learns": "learn",
    "learning": "learn",
    "predicts": "predict",
    "predicting": "predict",
    "identifies": "identify",
    "identifying": "identify",
    "corrects": "correct",
    "correcting": "correct",
    "removes": "remove",
    "fixes": "fix",
    "fixing": "fix",
    "expresses": "express",
    "expressed": "express",
    "separates": "separate",
    "separating": "separate",
    "labeled": "labelled",
}

_NLTK_READY = False
_NLTK_INITIALIZED_ATTEMPTED = False
_WN_LEMMATIZER = None
_STOPWORDS_SET = None


def _ensure_nltk_resources() -> None:
    """Attempts to initialize NLTK resources cleanly without hanging if offline."""
    global _NLTK_READY, _NLTK_INITIALIZED_ATTEMPTED, _WN_LEMMATIZER, _STOPWORDS_SET
    if _NLTK_INITIALIZED_ATTEMPTED:
        return
    _NLTK_INITIALIZED_ATTEMPTED = True

    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        from nltk.corpus import stopwords

        try:
            _STOPWORDS_SET = set(stopwords.words("english")) - NEGATION_WORDS
        except LookupError:
            try:
                nltk.download("stopwords", quiet=True)
                _STOPWORDS_SET = set(stopwords.words("english")) - NEGATION_WORDS
            except Exception:
                _STOPWORDS_SET = DEFAULT_STOPWORDS - NEGATION_WORDS

        try:
            _WN_LEMMATIZER = WordNetLemmatizer()
            _WN_LEMMATIZER.lemmatize("computers")
            _NLTK_READY = True
        except LookupError:
            try:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
                _WN_LEMMATIZER = WordNetLemmatizer()
                _WN_LEMMATIZER.lemmatize("computers")
                _NLTK_READY = True
            except Exception:
                _NLTK_READY = False
    except Exception as e:
        logger.info(f"Using built-in deterministic NLP tokenizer/lemmatizer ({e})")
        _STOPWORDS_SET = DEFAULT_STOPWORDS - NEGATION_WORDS
        _NLTK_READY = False


def normalize_whitespace(text: str) -> str:
    """Collapses multiple spaces, tabs, and newlines into single spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def clean_punctuation(text: str) -> str:
    """
    Lowercases text and removes unnecessary punctuation while preserving
    alphanumeric tokens, hyphens inside compound words, and negation contractions.
    """
    if not text:
        return ""
    lowered = text.lower()
    # Expand common negation contractions before punctuation removal
    contractions = {
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "shouldn't": "should not",
        "couldn't": "could not",
        "wouldn't": "would not",
    }
    for k, v in contractions.items():
        lowered = lowered.replace(k, v)

    # Replace slashes and punctuation with spaces
    cleaned = re.sub(r"[^a-z0-9\s\-]", " ", lowered)
    # Remove standalone hyphens
    cleaned = re.sub(r"(?<!\w)\-|\-(?!\w)", " ", cleaned)
    return normalize_whitespace(cleaned)


def tokenize_text(cleaned_text: str) -> List[str]:
    """Tokenizes cleaned text into words."""
    if not cleaned_text:
        return []
    return [tok for tok in cleaned_text.split(" ") if tok]


def remove_stopwords(tokens: List[str]) -> List[str]:
    """
    Removes stopwords while strictly preserving negation words ('not', 'no', 'never', etc.)
    and important technical acronyms ('ai', 'ml', 'cv', 'dl').
    """
    _ensure_nltk_resources()
    sw = _STOPWORDS_SET if _STOPWORDS_SET is not None else (DEFAULT_STOPWORDS - NEGATION_WORDS)
    filtered = []
    for tok in tokens:
        if tok in NEGATION_WORDS or tok in IMPORTANT_DOMAIN_TERMS:
            filtered.append(tok)
        elif tok not in sw and (len(tok) > 1 or tok.isdigit()):
            filtered.append(tok)
    return filtered


def lemmatize_token(token: str) -> str:
    """Lemmatizes a single token using domain mapping + NLTK WordNetLemmatizer."""
    if token in DOMAIN_LEMMA_MAP:
        return DOMAIN_LEMMA_MAP[token]
    _ensure_nltk_resources()
    if _NLTK_READY and _WN_LEMMATIZER is not None:
        try:
            lemma_n = _WN_LEMMATIZER.lemmatize(token, pos="n")
            if lemma_n != token:
                return lemma_n
            return _WN_LEMMATIZER.lemmatize(token, pos="v")
        except Exception:
            pass
    # Simple morphological fallback for plurals
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ses", "zes", "xes")):
        return token[:-1]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatizes a list of tokens."""
    return [lemmatize_token(t) for t in tokens]


def extract_keywords_and_phrases(original_text: str, filtered_tokens: List[str]) -> List[str]:
    """
    Extracts important technical phrases and domain keywords while preserving order
    and avoiding duplicates.
    """
    lower_orig = clean_punctuation(original_text)
    extracted: List[str] = []
    seen: Set[str] = set()

    # 1. Detect multi-word technical phrases first
    for phrase in TECHNICAL_PHRASES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", lower_orig):
            if phrase not in seen:
                extracted.append(phrase)
                seen.add(phrase)

    # 2. Add key individual tokens (prioritizing domain terms and negations)
    for tok in filtered_tokens:
        if tok not in seen and len(tok) >= 2:
            extracted.append(tok)
            seen.add(tok)

    return extracted


def has_negation_near_concept(text: str, target_terms: List[str], window: int = 4) -> bool:
    """
    Checks if a negation word ('not', 'no', 'never', 'without', 'neither') appears within
    `window` tokens before any of the target terms in the student answer.
    Prevents awarding marks when a student writes e.g. 'NLP does NOT help computers understand language'.
    """
    cleaned = clean_punctuation(text)
    tokens = tokenize_text(cleaned)
    if not tokens:
        return False

    for i, tok in enumerate(tokens):
        for term in target_terms:
            term_tokens = term.lower().split()
            if not term_tokens:
                continue
            if tok == term_tokens[0] or lemmatize_token(tok) == lemmatize_token(term_tokens[0]):
                start_idx = max(0, i - window)
                preceding = tokens[start_idx:i]
                if any(p in NEGATION_WORDS for p in preceding):
                    return True
    return False


def preprocess_student_answer(text: str) -> Dict[str, Any]:
    """
    Full NLP preprocessing pipeline returning:
    - original_answer
    - lowercase_text
    - cleaned_answer (stopwords removed, negations and technical terms preserved)
    - lemmatized_answer
    - tokens
    - filtered_tokens
    - lemmatized_tokens
    - keywords (important technical terms and phrases)
    - negations_detected
    """
    original = (text or "").strip()
    normalized = normalize_whitespace(original)
    punct_cleaned = clean_punctuation(normalized)
    tokens = tokenize_text(punct_cleaned)
    filtered_tokens = remove_stopwords(tokens)
    lemmatized_toks = lemmatize_tokens(filtered_tokens)
    keywords = extract_keywords_and_phrases(original, filtered_tokens)
    negations = [t for t in tokens if t in NEGATION_WORDS]

    return {
        "original_answer": original,
        "normalized_answer": normalized,
        "punct_cleaned_text": punct_cleaned,
        "cleaned_answer": " ".join(filtered_tokens),
        "lemmatized_answer": " ".join(lemmatized_toks),
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "lemmatized_tokens": lemmatized_toks,
        "keywords": keywords,
        "negations_detected": negations
    }
