"""
Report Export Service (PDF & CSV Generation).
Generates professionally styled PDF evaluation reports using ReportLab and clean CSV exports
for evaluation history and dataset benchmark validation results.
"""
import io
from datetime import datetime
from typing import Dict, Any, List
from xml.sax.saxutils import escape as xml_escape
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)


def _esc(val: Any) -> str:
    """Safely escapes XML special characters (&, <, >) for ReportLab Paragraph markup."""
    return xml_escape(str(val if val is not None else ""))


def generate_evaluation_pdf(eval_data: Dict[str, Any]) -> bytes:
    """
    Generates a professionally formatted PDF Evaluation Report for an individual student submission.
    Returns raw PDF bytes suitable for st.download_button or saving to disk.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Evaluation Report - {eval_data.get('student_id', '')} - {eval_data.get('question_id', '')}"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#1E1B4B"),
        spaceAfter=2 * mm
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
        spaceAfter=4 * mm
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#312E81"),
        spaceBefore=4 * mm,
        spaceAfter=2 * mm
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B")
    )
    small_style = ParagraphStyle(
        "SmallCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B")
    )
    badge_style = ParagraphStyle(
        "DisclaimerBadge",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#92400E")
    )

    story = []

    # Header
    story.append(Paragraph("INTELLIGENT STUDENT ASSIGNMENT EVALUATION ASSISTANT", title_style))
    story.append(Paragraph(
        f"Official Explainable AI Assessment & Faculty Review Report | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#4F46E5"), spaceAfter=4 * mm))

    # Supervision Notice Banner
    status = str(eval_data.get("review_status", "Pending Review"))
    banner_text = (
        f"SUPERVISION STATUS: {_esc(status.upper())} — "
        "AI-generated preliminary evaluation requires faculty verification before finalizing grades."
    )
    banner_table = Table([[Paragraph(banner_text, badge_style)]], colWidths=[178 * mm])
    banner_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#F59E0B")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(banner_table)
    story.append(Spacer(1, 4 * mm))

    # Student & Score Summary Table
    prelim = float(eval_data.get("preliminary_marks", 0.0))
    final = float(eval_data.get("final_marks", prelim))
    max_m = float(eval_data.get("maximum_marks", 5.0))
    pct = round((final / max_m) * 100.0, 1) if max_m > 0 else 0.0
    ocr_conf = float(eval_data.get("ocr_confidence", 0.0)) * 100.0
    tfidf_sim = float(eval_data.get("tfidf_similarity", 0.0)) * 100.0
    sem_sim = float(eval_data.get("semantic_similarity", 0.0)) * 100.0

    meta_data = [
        [
            Paragraph("<b>Evaluation ID:</b>", small_style),
            Paragraph(_esc(eval_data.get("evaluation_id", "N/A")), small_style),
            Paragraph("<b>Preliminary AI Marks:</b>", small_style),
            Paragraph(f"{prelim:g} / {max_m:g}", small_style),
        ],
        [
            Paragraph("<b>Student ID:</b>", small_style),
            Paragraph(_esc(eval_data.get("student_id", "N/A")), small_style),
            Paragraph("<b>Final Supervised Marks:</b>", small_style),
            Paragraph(f"<b>{final:g} / {max_m:g} ({pct}%)</b>", small_style),
        ],
        [
            Paragraph("<b>Question ID &amp; Subject:</b>", small_style),
            Paragraph(f"{_esc(eval_data.get('question_id', ''))} ({_esc(eval_data.get('subject', ''))})", small_style),
            Paragraph("<b>Answer Relevance:</b>", small_style),
            Paragraph(_esc(eval_data.get("answer_relevance", "N/A")), small_style),
        ],
        [
            Paragraph("<b>OCR Confidence:</b>", small_style),
            Paragraph(f"{ocr_conf:.1f}%", small_style),
            Paragraph("<b>TF-IDF / Semantic Sim:</b>", small_style),
            Paragraph(f"{tfidf_sim:.1f}% / {sem_sim:.1f}%", small_style),
        ],
    ]

    meta_table = Table(meta_data, colWidths=[40 * mm, 49 * mm, 44 * mm, 45 * mm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)

    # Question, Student Answer & Reference Answer
    story.append(Paragraph("1. Question &amp; Answer Comparison", section_style))
    qa_rows = [
        [Paragraph("<b>Question</b>", small_style), Paragraph(_esc(eval_data.get("question_text", "")), body_style)],
        [Paragraph("<b>Student Answer (OCR)</b>", small_style), Paragraph(_esc(eval_data.get("student_answer", "")), body_style)],
        [Paragraph("<b>Faculty Reference Answer</b>", small_style), Paragraph(_esc(eval_data.get("reference_answer", "")), body_style)],
    ]
    qa_table = Table(qa_rows, colWidths=[42 * mm, 136 * mm])
    qa_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2FF")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(qa_table)

    # Rubric Breakdown Table
    story.append(Paragraph("2. Explainable Rubric Concept Breakdown", section_style))
    rubric_header = [
        Paragraph("<b>Expected Concept</b>", small_style),
        Paragraph("<b>Status</b>", small_style),
        Paragraph("<b>Marks</b>", small_style),
        Paragraph("<b>Evidence from Student Answer</b>", small_style),
        Paragraph("<b>Confidence</b>", small_style),
    ]
    rubric_rows = [rubric_header]

    for c in eval_data.get("concept_results", []):
        c_marks = f"{float(c.get('marks_awarded', 0)):g} / {float(c.get('max_marks', 1)):g}"
        c_conf = f"{float(c.get('confidence', 0)) * 100:.0f}%"
        rubric_rows.append([
            Paragraph(_esc(c.get("expected_concept", "")), small_style),
            Paragraph(_esc(c.get("status", "Missing")), small_style),
            Paragraph(c_marks, small_style),
            Paragraph(_esc(c.get("evidence", "None")), small_style),
            Paragraph(c_conf, small_style),
        ])

    r_table = Table(rubric_rows, colWidths=[46 * mm, 32 * mm, 18 * mm, 60 * mm, 22 * mm])
    r_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E1B4B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    # Ensure white header text in Paragraph
    for idx in range(len(rubric_header)):
        rubric_rows[0][idx].style = ParagraphStyle(
            "HeaderWhite", parent=small_style, fontName="Helvetica-Bold", textColor=colors.white
        )
    story.append(r_table)

    # Feedback & Faculty Comments
    story.append(Paragraph("3. Personalized Feedback &amp; Faculty Review Notes", section_style))
    fb_rows = [
        [Paragraph("<b>Constructive Feedback</b>", small_style), Paragraph(_esc(eval_data.get("feedback", "")), body_style)],
    ]
    if eval_data.get("faculty_comments"):
        fb_rows.append([
            Paragraph("<b>Faculty Reviewer Comments</b>", small_style),
            Paragraph(_esc(eval_data.get("faculty_comments", "")), body_style)
        ])
    fb_table = Table(fb_rows, colWidths=[42 * mm, 136 * mm])
    fb_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0FDF4")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(fb_table)

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def evaluations_to_csv_bytes(evaluations: List[Dict[str, Any]]) -> bytes:
    """Exports a list of evaluation dictionaries to clean CSV bytes."""
    if not evaluations:
        df = pd.DataFrame(columns=[
            "evaluation_id", "student_id", "question_id", "subject",
            "preliminary_marks", "final_marks", "maximum_marks", "percentage",
            "answer_relevance", "tfidf_similarity", "semantic_similarity",
            "ocr_confidence", "review_status", "student_answer", "feedback", "created_at"
        ])
        return df.to_csv(index=False).encode("utf-8")

    export_rows = []
    for ev in evaluations:
        export_rows.append({
            "evaluation_id": ev.get("evaluation_id"),
            "student_id": ev.get("student_id"),
            "question_id": ev.get("question_id"),
            "subject": ev.get("subject"),
            "preliminary_marks": ev.get("preliminary_marks"),
            "final_marks": ev.get("final_marks"),
            "maximum_marks": ev.get("maximum_marks"),
            "percentage": ev.get("percentage"),
            "answer_relevance": ev.get("answer_relevance"),
            "tfidf_similarity": ev.get("tfidf_similarity"),
            "semantic_similarity": ev.get("semantic_similarity"),
            "ocr_confidence": ev.get("ocr_confidence"),
            "review_status": ev.get("review_status"),
            "student_answer": ev.get("student_answer"),
            "feedback": ev.get("feedback"),
            "faculty_comments": ev.get("faculty_comments", ""),
            "created_at": ev.get("created_at")
        })
    df = pd.DataFrame(export_rows)
    return df.to_csv(index=False).encode("utf-8")
