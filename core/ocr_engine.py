"""
OCR Engine Module for Student Answer Sheet Evaluation.
Primary Engine: EasyOCR (CPU-compatible, gpu=False).
Fallback Engines: PaddleOCR / Tesseract OCR (if EasyOCR model weights are offline or unavailable).
Provides structured output with bounding boxes, confidence score calculation, and automatic field parsing.
"""
import io
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
from PIL import Image

from config import logger, DEFAULT_SETTINGS
from core.image_processing import (
    load_image,
    rotate_image,
    crop_image_margins,
    preprocess_image_for_ocr,
    draw_ocr_bounding_boxes
)
from core.text_extraction import parse_answer_sheet_text

# Module-level singleton cache for OCR readers so models load once
_EASYOCR_READER = None
_EASYOCR_FAILED = False
_PADDLEOCR_READER = None
_PADDLEOCR_FAILED = False


def get_easyocr_reader():
    """Initializes and caches the EasyOCR Reader on CPU (gpu=False)."""
    global _EASYOCR_READER, _EASYOCR_FAILED
    if _EASYOCR_READER is not None:
        return _EASYOCR_READER
    if _EASYOCR_FAILED:
        return None

    try:
        import easyocr
        logger.info("Initializing EasyOCR Reader (CPU mode)...")
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
        logger.info("EasyOCR Reader initialized successfully.")
        return _EASYOCR_READER
    except Exception as e:
        _EASYOCR_FAILED = True
        logger.warning(f"EasyOCR initialization failed or unavailable ({e}). Will use fallback OCR engine.")
        return None


def get_paddleocr_reader():
    """Initializes and caches PaddleOCR as a local fallback OCR engine if available."""
    global _PADDLEOCR_READER, _PADDLEOCR_FAILED
    if _PADDLEOCR_READER is not None:
        return _PADDLEOCR_READER
    if _PADDLEOCR_FAILED:
        return None

    try:
        from paddleocr import PaddleOCR
        logger.info("Initializing PaddleOCR fallback reader...")
        try:
            _PADDLEOCR_READER = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
        except TypeError:
            _PADDLEOCR_READER = PaddleOCR(lang="en")
        return _PADDLEOCR_READER
    except Exception as e:
        _PADDLEOCR_FAILED = True
        logger.warning(f"PaddleOCR fallback unavailable: {e}")
        return None


def _group_boxes_into_lines(detections: List[Dict[str, Any]], y_tolerance: float = 18.0) -> List[str]:
    """
    Sorts OCR text boxes vertically (top-to-bottom) and horizontally (left-to-right)
    within each text line so multi-column headers like 'Student ID: MCA001    Question: Q1'
    and wrapped lines are reconstructed accurately.
    """
    if not detections:
        return []

    items = []
    for d in detections:
        bbox = d.get("bbox")
        text = str(d.get("text", "")).strip()
        if not text:
            continue
        if bbox and len(bbox) >= 4:
            pts = np.array(bbox)
            if pts.ndim == 2:
                y_center = float(np.mean(pts[:, 1]))
                x_left = float(np.min(pts[:, 0]))
                height = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            else:
                y_center = float((bbox[1] + bbox[3]) / 2.0)
                x_left = float(bbox[0])
                height = float(abs(bbox[3] - bbox[1]))
        else:
            y_center = 0.0
            x_left = 0.0
            height = 20.0
        items.append({"text": text, "y": y_center, "x": x_left, "h": max(10.0, height)})

    if not items:
        return []

    # Sort primarily by y coordinate
    items.sort(key=lambda item: item["y"])

    lines_clusters: List[List[Dict[str, Any]]] = []
    for item in items:
        placed = False
        for cluster in lines_clusters:
            avg_y = sum(c["y"] for c in cluster) / len(cluster)
            avg_h = sum(c["h"] for c in cluster) / len(cluster)
            tol = max(y_tolerance, avg_h * 0.55)
            if abs(item["y"] - avg_y) <= tol:
                cluster.append(item)
                placed = True
                break
        if not placed:
            lines_clusters.append([item])

    # Sort each line left-to-right
    reconstructed_lines: List[str] = []
    for cluster in lines_clusters:
        cluster.sort(key=lambda c: c["x"])
        # If two segments on the same line are far apart horizontally (like Student ID and Question: Q1),
        # keep them as separate logical lines or separated by clear delimiter
        if len(cluster) == 2 and (cluster[1]["x"] - cluster[0]["x"] > 220):
            reconstructed_lines.append(cluster[0]["text"])
            reconstructed_lines.append(cluster[1]["text"])
        else:
            line_str = " ".join(c["text"] for c in cluster)
            reconstructed_lines.append(line_str)

    return reconstructed_lines


def _run_easyocr(image_np: np.ndarray) -> Optional[Dict[str, Any]]:
    """Executes EasyOCR on a numpy image array."""
    reader = get_easyocr_reader()
    if reader is None:
        return None

    try:
        results = reader.readtext(image_np, detail=1, paragraph=False)
        detections = []
        confidences = []

        for bbox, text, conf in results:
            clean_txt = str(text).strip()
            if clean_txt:
                conf_val = float(conf)
                detections.append({
                    "bbox": [[int(pt[0]), int(pt[1])] for pt in bbox],
                    "text": clean_txt,
                    "confidence": round(conf_val, 4)
                })
                confidences.append(conf_val)

        lines = _group_boxes_into_lines(detections)
        avg_conf = round(float(np.mean(confidences)), 4) if confidences else 0.0
        return {
            "engine": "EasyOCR",
            "detections": detections,
            "lines": lines,
            "raw_text": "\n".join(lines),
            "confidence": avg_conf
        }
    except Exception as e:
        logger.warning(f"EasyOCR execution error: {e}")
        return None


def _run_tesseract(image_np: np.ndarray) -> Optional[Dict[str, Any]]:
    """Executes pytesseract OCR with bounding box and confidence extraction if Tesseract binary is available."""
    try:
        import pytesseract
        # Common Windows installation paths for Tesseract
        win_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
        ]
        for p in win_paths:
            if os.path.exists(p):
                pytesseract.pytesseract.tesseract_cmd = p
                break

        data = pytesseract.image_to_data(image_np, output_type=pytesseract.Output.DICT)
        detections = []
        confidences = []
        n_boxes = len(data.get("text", []))

        for i in range(n_boxes):
            txt = str(data["text"][i]).strip()
            try:
                conf_raw = float(data["conf"][i])
            except Exception:
                conf_raw = -1.0
            if txt and conf_raw >= 0:
                x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
                conf_val = min(1.0, max(0.0, conf_raw / 100.0))
                detections.append({
                    "bbox": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                    "text": txt,
                    "confidence": round(conf_val, 4)
                })
                confidences.append(conf_val)

        raw_text = pytesseract.image_to_string(image_np).strip()
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if not lines and detections:
            lines = _group_boxes_into_lines(detections)
            raw_text = "\n".join(lines)

        avg_conf = round(float(np.mean(confidences)), 4) if confidences else 0.0
        if not raw_text:
            return None

        return {
            "engine": "Tesseract OCR",
            "detections": detections,
            "lines": lines,
            "raw_text": raw_text,
            "confidence": avg_conf
        }
    except Exception as e:
        logger.warning(f"Tesseract fallback unavailable: {e}")
        return None


def _run_paddleocr(image_np: np.ndarray) -> Optional[Dict[str, Any]]:
    """Executes PaddleOCR if available."""
    reader = get_paddleocr_reader()
    if reader is None:
        return None
    try:
        if len(image_np.shape) == 2:
            import cv2
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)

        result = reader.ocr(image_np)
        detections = []
        confidences = []

        if result and isinstance(result, list):
            first_page = result[0]
            if isinstance(first_page, list):
                for line_item in first_page:
                    if len(line_item) >= 2:
                        bbox = line_item[0]
                        txt, conf = line_item[1][0], float(line_item[1][1])
                        if str(txt).strip():
                            detections.append({
                                "bbox": [[int(pt[0]), int(pt[1])] for pt in bbox],
                                "text": str(txt).strip(),
                                "confidence": round(conf, 4)
                            })
                            confidences.append(conf)
            elif isinstance(first_page, dict):
                rec_texts = first_page.get("rec_texts", [])
                rec_scores = first_page.get("rec_scores", [])
                dt_polys = first_page.get("dt_polys", [])
                for idx, txt in enumerate(rec_texts):
                    if str(txt).strip():
                        conf = float(rec_scores[idx]) if idx < len(rec_scores) else 0.9
                        poly = dt_polys[idx] if idx < len(dt_polys) else [[0, 0], [10, 0], [10, 10], [0, 10]]
                        detections.append({
                            "bbox": [[int(pt[0]), int(pt[1])] for pt in poly],
                            "text": str(txt).strip(),
                            "confidence": round(conf, 4)
                        })
                        confidences.append(conf)

        if not detections:
            return None

        lines = _group_boxes_into_lines(detections)
        avg_conf = round(float(np.mean(confidences)), 4) if confidences else 0.0
        return {
            "engine": "PaddleOCR",
            "detections": detections,
            "lines": lines,
            "raw_text": "\n".join(lines),
            "confidence": avg_conf
        }
    except Exception as e:
        logger.warning(f"PaddleOCR error: {e}")
        return None


def perform_ocr_on_image(
    image_source: Union[str, Path, bytes, io.BytesIO, Image.Image],
    rotation_angle: int = 0,
    crop_margins: Optional[Dict[str, float]] = None,
    apply_denoise: bool = True,
    apply_clahe: bool = True,
    apply_threshold: bool = False,
    apply_deskew: bool = False,
    confidence_warning_threshold: float = 0.75,
    engine_preference: str = "auto"
) -> Dict[str, Any]:
    """
    Complete end-to-end OCR pipeline:
    1. Load and validate image
    2. Rotate and crop if configured
    3. Preprocess with OpenCV
    4. Run OCR (EasyOCR primary, PaddleOCR/Tesseract fallback)
    5. Draw bounding boxes on preview image
    6. Parse structured fields (student_id, question_id, question_text, student_answer)
    7. Return structured dictionary
    """
    pil_img, metadata = load_image(image_source)
    if not metadata.get("is_valid") or pil_img is None:
        return {
            "success": False,
            "error": metadata.get("error", "Invalid image"),
            "metadata": metadata,
            "student_id": None,
            "question_id": None,
            "question_text": "",
            "student_answer": "",
            "ocr_confidence": 0.0,
            "raw_text": "",
            "bounding_boxes": [],
            "warnings": [metadata.get("error", "Failed to load image.")]
        }

    # Apply rotation and cropping
    working_pil = rotate_image(pil_img, rotation_angle)
    if crop_margins:
        working_pil = crop_image_margins(
            working_pil,
            top_pct=crop_margins.get("top", 0.0),
            bottom_pct=crop_margins.get("bottom", 0.0),
            left_pct=crop_margins.get("left", 0.0),
            right_pct=crop_margins.get("right", 0.0),
        )

    # Apply OpenCV preprocessing
    preproc = preprocess_image_for_ocr(
        working_pil,
        apply_denoise=apply_denoise,
        apply_clahe=apply_clahe,
        apply_threshold=apply_threshold,
        apply_deskew=apply_deskew
    )
    processed_arr = preproc["processed_array"]

    # Determine engine execution order
    ocr_output = None
    engines_to_try = ["easyocr", "paddleocr", "tesseract"]
    if engine_preference == "tesseract":
        engines_to_try = ["tesseract", "easyocr", "paddleocr"]
    elif engine_preference == "paddleocr":
        engines_to_try = ["paddleocr", "easyocr", "tesseract"]

    for eng in engines_to_try:
        if eng == "easyocr":
            ocr_output = _run_easyocr(processed_arr)
        elif eng == "paddleocr":
            ocr_output = _run_paddleocr(processed_arr)
        elif eng == "tesseract":
            ocr_output = _run_tesseract(processed_arr)
        if ocr_output and ocr_output.get("raw_text", "").strip():
            break

    if not ocr_output or not ocr_output.get("raw_text", "").strip():
        return {
            "success": False,
            "error": "OCR engine could not extract readable text from the image. Please verify image clarity or enter text manually.",
            "metadata": metadata,
            "original_image": working_pil,
            "processed_image": preproc["processed_pil"],
            "annotated_image": working_pil,
            "preprocessing_steps": preproc["steps_applied"],
            "student_id": None,
            "question_id": None,
            "question_text": "",
            "student_answer": "",
            "ocr_confidence": 0.0,
            "ocr_engine_used": "None",
            "raw_text": "",
            "bounding_boxes": [],
            "warnings": ["OCR failed to detect text. You may enter or correct the fields manually below."]
        }

    # Parse structured fields from OCR output
    parsed = parse_answer_sheet_text(ocr_output["raw_text"], ocr_output.get("lines"))
    conf = float(ocr_output.get("confidence", 0.0))
    warnings = list(parsed.get("extraction_warnings", []))

    if conf < confidence_warning_threshold:
        warnings.append(
            f"Low OCR Confidence Warning ({conf * 100:.1f}% < {confidence_warning_threshold * 100:.0f}%). "
            "Please carefully review and correct the extracted Student ID, Question ID, and Answer Text before grading."
        )

    annotated_pil = draw_ocr_bounding_boxes(working_pil, ocr_output.get("detections", []))

    return {
        "success": True,
        "error": None,
        "metadata": metadata,
        "original_image": working_pil,
        "processed_image": preproc["processed_pil"],
        "annotated_image": annotated_pil,
        "preprocessing_steps": preproc["steps_applied"],
        "student_id": parsed["student_id"],
        "question_id": parsed["question_id"],
        "question_text": parsed["question_text"],
        "student_answer": parsed["student_answer"],
        "ocr_confidence": conf,
        "ocr_engine_used": ocr_output.get("engine", "EasyOCR"),
        "raw_text": ocr_output["raw_text"],
        "lines": ocr_output.get("lines", []),
        "bounding_boxes": ocr_output.get("detections", []),
        "warnings": warnings,
        "low_confidence_warning": conf < confidence_warning_threshold
    }
