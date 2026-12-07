"""
Structured Text Extraction Parser for OCR Output from Student Answer Sheets.
Robustly extracts:
- Student ID (e.g., 'Student ID: MCA001', 'ID: MCA001', 'Student: MCA001')
- Question ID (e.g., 'Question: Q1', 'Q1', 'Question 1', 'Question No. 1')
- Question Text
- Student Answer Text
"""
import re
from typing import Dict, Any, List, Optional


# Common OCR character confusion fixes for Student IDs & Question IDs
def _normalize_id_token(token: str) -> str:
    """Fixes common OCR character confusions like 'MCAO01' -> 'MCA001' or 'Q!' -> 'Q1'."""
    token = token.strip().upper()
    token = re.sub(r"[^A-Z0-9_-]", "", token)
    # Fix MCA followed by letter O instead of digit 0
    if token.startswith("MCA"):
        prefix = "MCA"
        suffix = token[3:].replace("O", "0").replace("I", "1").replace("L", "1")
        token = prefix + suffix
    return token


def _normalize_question_id(raw_qid: str) -> Optional[str]:
    """Converts variations like 'Q1', '1', 'Q-1', 'QO1', 'Ql' into canonical 'Q1'."""
    if not raw_qid:
        return None
    s = raw_qid.strip().upper()
    s = s.replace("O", "0").replace("I", "1").replace("L", "1").replace("|", "1")
    m = re.search(r"Q?[-_\s]*0*([1-9][0-9]*)", s)
    if m:
        return f"Q{m.group(1)}"
    return None


def extract_student_id(text: str) -> Optional[str]:
    """
    Extracts Student ID from OCR text supporting formats:
    - Student ID: MCA001
    - Student ID - MCA001
    - ID: MCA001
    - Roll No: MCA001
    - Student: MCA001
    - Standalone MCA001 pattern
    """
    if not text:
        return None

    # Pattern 1: Explicit labeled Student ID
    patterns = [
        r"(?:Student\s*ID|Student\s*No\.?|Roll\s*No\.?|Reg(?:istration)?\s*No\.?|Student|ID)\s*[:=\-\.]+\s*([A-Za-z]{2,6}\s*[0-9OIl]{2,6})",
        r"(?:Student\s*ID|Student\s*No\.?|ID)\s+([A-Za-z]{2,6}[0-9OIl]{2,6})",
        r"\b(MCA\s*[0-9OIl]{3,4})\b",
        r"\b([A-Z]{2,5}[0-9]{3,6})\b"
    ]

    for pat in patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            candidate = re.sub(r"\s+", "", match.group(1))
            norm = _normalize_id_token(candidate)
            if len(norm) >= 4 and norm not in {"QUESTION", "ANSWER", "SHEET", "DEPT"}:
                return norm

    return None


def extract_question_id(text: str) -> Optional[str]:
    """
    Extracts Question ID supporting variations:
    - Question: Q1
    - Question ID: Q1
    - Question No. 1 / Question Number 1
    - Question 1:
    - Q1: / Q.1 / Q-1
    """
    if not text:
        return None

    patterns = [
        r"Question\s*(?:ID|No\.?|Number)?\s*[:=\-\.]*\s*(Q\s*[0-9OIl]{1,2})\b",
        r"Question\s*(?:ID|No\.?|Number)?\s*[:=\-\.]+\s*([0-9]{1,2})\b",
        r"\bQuestion\s+([0-9]{1,2})\b",
        r"\b(Q[-_\.]?[0-9OIl]{1,2})\b"
    ]

    for pat in patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            norm = _normalize_question_id(match.group(1))
            if norm:
                return norm

    return None


def parse_answer_sheet_text(raw_text: str, lines: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Parses the full OCR text from a student answer sheet into structured fields:
    - student_id
    - question_id
    - question_text
    - student_answer
    - extraction_warnings
    """
    if not raw_text or not raw_text.strip():
        return {
            "student_id": None,
            "question_id": None,
            "question_text": "",
            "student_answer": "",
            "extraction_warnings": ["No readable text extracted from image."]
        }

    # Normalize line breaks
    if lines and len(lines) > 0:
        clean_lines = [ln.strip() for ln in lines if ln and ln.strip()]
    else:
        clean_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    full_text = "\n".join(clean_lines)
    warnings: List[str] = []

    student_id = extract_student_id(full_text)
    question_id = extract_question_id(full_text)

    if not student_id:
        warnings.append("Could not automatically detect Student ID. Please verify or enter manually.")
    if not question_id:
        warnings.append("Could not automatically detect Question ID. Fallback question matching or manual selection required.")

    # Filter out header/footer noise lines
    filtered_lines: List[str] = []
    for ln in clean_lines:
        ln_upper = ln.upper()
        if "MCA DEPARTMENT" in ln_upper or "STUDENT ANSWER SHEET" in ln_upper:
            continue
        if re.match(r"^[-_=]{3,}$", ln):
            continue
        if re.match(r"^END\s+OF\s+ANSWER\.?$", ln_upper):
            continue
        filtered_lines.append(ln)

    # Locate Question section and Student Answer section
    question_lines: List[str] = []
    answer_lines: List[str] = []

    mode = "HEADER"
    for ln in filtered_lines:
        # Check if this line is the Student ID / Question ID header row
        has_sid_label = bool(re.search(r"(?:Student\s*ID|Roll\s*No|\bID\s*:)", ln, re.IGNORECASE))
        has_qid_header = bool(re.search(r"Question\s*(?:ID|No\.?)?\s*:\s*Q?\d+\s*$", ln, re.IGNORECASE))

        # Check if line starts "Student Answer:" or "Answer:"
        ans_header_match = re.match(
            r"^(?:Student\s+Answer|Answer|Ans|Response)\s*[:\-]\s*(.*)$",
            ln,
            flags=re.IGNORECASE
        )
        if ans_header_match:
            mode = "ANSWER"
            remainder = ans_header_match.group(1).strip()
            if remainder:
                answer_lines.append(remainder)
            continue

        # Check if line starts "Question:" or "Question 1:"
        q_header_match = re.match(
            r"^(?:Question\s*(?:No\.?\s*\d+|\d+|Q\d+)?|Q\d+)\s*[:\-]\s*(.*)$",
            ln,
            flags=re.IGNORECASE
        )
        if q_header_match and mode != "ANSWER":
            remainder = q_header_match.group(1).strip()
            # If remainder is just "Q1", it's the top header ID, not the question text itself
            if re.match(r"^Q?\d+$", remainder, flags=re.IGNORECASE):
                continue
            mode = "QUESTION"
            if remainder:
                question_lines.append(remainder)
            continue

        if has_sid_label or has_qid_header:
            # Strip out the header portion if anything else is on that line
            continue

        if mode == "QUESTION":
            question_lines.append(ln)
        elif mode == "ANSWER":
            answer_lines.append(ln)
        else:
            # Heuristic when explicit labels were missed by OCR
            if ln.endswith("?") and not question_lines:
                question_lines.append(ln)
                mode = "AFTER_QUESTION"
            elif mode == "AFTER_QUESTION" or question_lines:
                answer_lines.append(ln)

    question_text = " ".join(question_lines).strip()
    student_answer = " ".join(answer_lines).strip()

    # Fallback regex extraction if line-state machine missed question or answer
    if not student_answer:
        ans_match = re.search(
            r"(?:Student\s*Answer|Answer|Ans)\s*[:\-]?\s*(.+?)(?:End\s+of\s+answer|$)",
            full_text,
            flags=re.IGNORECASE | re.DOTALL
        )
        if ans_match:
            student_answer = " ".join(ans_match.group(1).strip().split())

    if not question_text:
        q_match = re.search(
            r"Question\s*[:\-]\s*(?!Q\d+\b)(.+?)(?:Student\s*Answer|Answer\s*:|$)",
            full_text,
            flags=re.IGNORECASE | re.DOTALL
        )
        if q_match:
            q_candidate = " ".join(q_match.group(1).strip().split())
            # Remove leading Q1 if accidentally captured
            q_candidate = re.sub(r"^(?:Question\s*:?\s*)?Q\d+\s*", "", q_candidate, flags=re.IGNORECASE).strip()
            question_text = q_candidate

    # Final fallback: if still no student_answer, take non-header lines that don't end with '?'
    if not student_answer and filtered_lines:
        non_q = [
            l for l in filtered_lines
            if not l.endswith("?")
            and not re.search(r"Student\s*ID|Question\s*:", l, re.IGNORECASE)
        ]
        if non_q:
            student_answer = " ".join(non_q).strip()

    # Clean trailing "End of answer" if attached
    student_answer = re.sub(r"\s*End\s+of\s+answer\.?\s*$", "", student_answer, flags=re.IGNORECASE).strip()
    question_text = re.sub(r"\s*Student\s+Answer\s*:?.*$", "", question_text, flags=re.IGNORECASE).strip()

    if not student_answer:
        warnings.append("Student answer text could not be clearly separated. Please review raw OCR output.")

    return {
        "student_id": student_id,
        "question_id": question_id,
        "question_text": question_text,
        "student_answer": student_answer,
        "extraction_warnings": warnings
    }
