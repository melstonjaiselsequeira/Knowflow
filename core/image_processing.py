"""
Computer Vision & Image Preprocessing Pipeline for Student Answer Sheets.
Supports PNG, JPG, JPEG, WebP, and PDF inputs with rotation, cropping, grayscale conversion,
noise reduction, CLAHE contrast enhancement, adaptive thresholding, deskewing, and bounding box annotation.
"""
import io
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List, Union
import numpy as np
import cv2
from PIL import Image, ImageOps

from config import logger


def load_image(image_source: Union[str, Path, bytes, io.BytesIO, Image.Image]) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
    """
    Loads an image or first page of a PDF into a PIL RGB Image and extracts metadata.
    Returns (PIL_Image, metadata_dict).
    """
    metadata: Dict[str, Any] = {
        "filename": "uploaded_image.png",
        "format": "PNG",
        "width": 0,
        "height": 0,
        "mode": "RGB",
        "size_kb": 0.0,
        "is_valid": False,
        "error": None
    }

    try:
        pil_img: Optional[Image.Image] = None

        if isinstance(image_source, Image.Image):
            pil_img = image_source.copy()
            metadata["format"] = image_source.format or "PIL"
        elif isinstance(image_source, (str, Path)):
            path = Path(image_source)
            metadata["filename"] = path.name
            if not path.exists():
                metadata["error"] = f"File not found: {path}"
                return None, metadata
            metadata["size_kb"] = round(path.stat().st_size / 1024.0, 2)
            if path.suffix.lower() == ".pdf":
                pil_img = _load_pdf_page(path.read_bytes())
                metadata["format"] = "PDF"
            else:
                pil_img = Image.open(path)
                metadata["format"] = pil_img.format or path.suffix.upper().strip(".")
        elif isinstance(image_source, (bytes, bytearray)):
            metadata["size_kb"] = round(len(image_source) / 1024.0, 2)
            if image_source[:4] == b"%PDF":
                pil_img = _load_pdf_page(bytes(image_source))
                metadata["format"] = "PDF"
            else:
                pil_img = Image.open(io.BytesIO(image_source))
                metadata["format"] = pil_img.format or "BYTES"
        elif hasattr(image_source, "read"):
            name = getattr(image_source, "name", "uploaded_file.png")
            metadata["filename"] = name
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            raw_bytes = image_source.read()
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            metadata["size_kb"] = round(len(raw_bytes) / 1024.0, 2)
            if not raw_bytes:
                metadata["error"] = "Empty file uploaded."
                return None, metadata
            if str(name).lower().endswith(".pdf") or raw_bytes[:4] == b"%PDF":
                pil_img = _load_pdf_page(raw_bytes)
                metadata["format"] = "PDF"
            else:
                pil_img = Image.open(io.BytesIO(raw_bytes))
                metadata["format"] = pil_img.format or Path(name).suffix.upper().strip(".")
        else:
            metadata["error"] = "Unsupported image source type."
            return None, metadata

        if pil_img is None:
            metadata["error"] = "Could not decode image."
            return None, metadata

        # Handle EXIF orientation and convert to RGB
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        w, h = pil_img.size
        if w < 10 or h < 10:
            metadata["error"] = f"Image dimensions too small ({w}x{h})."
            return None, metadata

        # Check if image is completely blank/uniform
        arr = np.array(pil_img)
        if np.std(arr) < 1.0:
            metadata["error"] = "Image appears completely blank or empty."
            return None, metadata

        metadata["width"] = w
        metadata["height"] = h
        metadata["mode"] = pil_img.mode
        metadata["is_valid"] = True
        return pil_img, metadata

    except Exception as e:
        logger.error(f"Image load error: {e}")
        metadata["error"] = f"Invalid or unsupported image file: {str(e)}"
        return None, metadata


def _load_pdf_page(pdf_bytes: bytes, page_num: int = 0) -> Optional[Image.Image]:
    """Converts a PDF page to a PIL Image using PyMuPDF (pymupdf) or pypdfium2."""
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz  # legacy PyMuPDF alias
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        if len(doc) == 0:
            return None
        page = doc.load_page(min(page_num, len(doc) - 1))
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img
    except Exception as e:
        logger.warning(f"PyMuPDF PDF load failed ({e}), trying pypdfium2...")
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(pdf_bytes)
            page = pdf[min(page_num, len(pdf) - 1)]
            pil_image = page.render(scale=2.0).to_pil()
            return pil_image.convert("RGB")
        except Exception as e2:
            logger.error(f"PDF conversion failed: {e2}")
            return None


def rotate_image(image: Image.Image, angle: int) -> Image.Image:
    """Rotates a PIL image by angle degrees (clockwise)."""
    if angle % 360 == 0:
        return image
    return image.rotate(-angle, expand=True, fillcolor=(255, 255, 255))


def crop_image_margins(
    image: Image.Image,
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
    left_pct: float = 0.0,
    right_pct: float = 0.0
) -> Image.Image:
    """Crops percentage margins from the edges of a PIL image."""
    if all(p <= 0.0 for p in [top_pct, bottom_pct, left_pct, right_pct]):
        return image

    w, h = image.size
    left = int(w * (left_pct / 100.0))
    top = int(h * (top_pct / 100.0))
    right = int(w * (1.0 - right_pct / 100.0))
    bottom = int(h * (1.0 - bottom_pct / 100.0))

    if right - left < 50 or bottom - top < 50:
        return image
    return image.crop((left, top, right, bottom))


def deskew_image(gray_img: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Estimates skew angle of document text lines and deskews the grayscale image if skew > 0.5 deg.
    Returns (deskewed_gray, detected_angle).
    """
    try:
        # Invert image so text pixels are foreground
        inv = cv2.bitwise_not(gray_img)
        thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 100:
            return gray_img, 0.0

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle

        # Only deskew subtle document tilts between 0.5 and 15 degrees
        if abs(angle) < 0.5 or abs(angle) > 15.0:
            return gray_img, 0.0

        (h, w) = gray_img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray_img, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )
        return rotated, round(float(angle), 2)
    except Exception as e:
        logger.warning(f"Deskew computation skipped: {e}")
        return gray_img, 0.0


def preprocess_image_for_ocr(
    pil_image: Image.Image,
    apply_denoise: bool = True,
    apply_clahe: bool = True,
    apply_threshold: bool = False,
    apply_deskew: bool = False
) -> Dict[str, Any]:
    """
    Full OpenCV preprocessing pipeline:
    1. RGB to Grayscale conversion
    2. Optional Deskewing
    3. Noise reduction (fastNlMeansDenoising / Gaussian blur)
    4. Contrast enhancement (CLAHE)
    5. Optional Adaptive / Otsu thresholding
    Returns dictionary containing processed numpy array, PIL preview image, and pipeline steps applied.
    """
    rgb_arr = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    steps_applied = ["Grayscale Conversion"]
    skew_angle = 0.0

    if apply_deskew:
        gray, skew_angle = deskew_image(gray)
        steps_applied.append(f"Deskew ({skew_angle}°)")

    if apply_denoise:
        # Gentle bilateral filter preserves sharp character edges while smoothing noise
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
        steps_applied.append("Bilateral Noise Reduction")

    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        steps_applied.append("CLAHE Contrast Enhancement")

    if apply_threshold:
        gray = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21,
            C=10
        )
        steps_applied.append("Adaptive Gaussian Thresholding")

    processed_pil = Image.fromarray(gray).convert("RGB")
    return {
        "processed_array": gray,
        "processed_pil": processed_pil,
        "steps_applied": steps_applied,
        "skew_angle": skew_angle
    }


def draw_ocr_bounding_boxes(pil_image: Image.Image, bounding_boxes: List[Dict[str, Any]]) -> Image.Image:
    """
    Draws detected OCR bounding boxes and confidence scores on a copy of the image.
    """
    annotated = np.array(pil_image.convert("RGB")).copy()
    for item in bounding_boxes:
        bbox = item.get("bbox")
        conf = float(item.get("confidence", 0.0))
        if not bbox or len(bbox) < 4:
            continue
        try:
            pts = np.array(bbox, dtype=np.int32)
            # Color based on confidence: Green (>=0.80), Amber (0.60-0.80), Red (<0.60)
            if conf >= 0.80:
                color = (16, 185, 129)  # Emerald green
            elif conf >= 0.60:
                color = (245, 158, 11)  # Amber
            else:
                color = (239, 68, 68)   # Red

            if pts.ndim == 2 and pts.shape[0] == 4:
                cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
                x_min, y_min = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
            else:
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                x_min, y_min = x1, y1

            label = f"{int(conf * 100)}%"
            cv2.putText(
                annotated, label, (max(0, x_min), max(14, y_min - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 41, 59), 1, cv2.LINE_AA
            )
        except Exception:
            continue

    return Image.fromarray(annotated)
