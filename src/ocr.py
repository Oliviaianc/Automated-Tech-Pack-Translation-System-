"""OCR module for extracting text from tech pack images.

Uses PaddleOCR for text detection and recognition optimized
for mixed English/Chinese content on garment tech packs.
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from .utils import logger


# Lazy import for PaddleOCR to avoid loading at module import time
_paddle_ocr = None


def _get_paddle_ocr(config: dict = None):
    """Get or initialize the PaddleOCR instance (lazy loading).

    Args:
        config: Configuration dictionary.

    Returns:
        PaddleOCR instance.
    """
    global _paddle_ocr
    if _paddle_ocr is None:
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise ImportError(
                "PaddleOCR is required. Install with: pip install paddleocr"
            )

        ocr_config = config.get("ocr", {}) if config else {}

        _paddle_ocr = PaddleOCR(
            lang=ocr_config.get("language", "en"),
            ocr_version="PP-OCRv4",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            text_det_limit_side_len=4000,
            text_det_limit_type="max",
            text_det_thresh=ocr_config.get("text_det_thresh", 0.1),
            text_det_box_thresh=ocr_config.get("text_det_box_thresh", 0.2),
            text_rec_score_thresh=0.1,
            text_recognition_batch_size=ocr_config.get("rec_batch_size", 6),
        )
        logger.info("PaddleOCR initialized (PP-OCRv4, doc-preprocessor disabled)")
    return _paddle_ocr


def extract_text(image: np.ndarray, config: dict = None) -> List[Dict[str, Any]]:
    """Extract all text from an image using PaddleOCR.

    Performs both text detection (finding text regions) and
    text recognition (reading the text).

    Args:
        image: Input image (BGR or grayscale numpy array).
        config: Configuration dictionary.

    Returns:
        List of text blocks, each containing:
        - text: Recognized text string
        - confidence: Recognition confidence score
        - bbox: Bounding box [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        - center: (cx, cy) center point of the bounding box
    """
    ocr = _get_paddle_ocr(config)

    # PaddleOCR expects BGR image (convert if grayscale)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Upscale small images for better OCR accuracy
    h, w = image.shape[:2]
    scale = 1.0
    if w < 2000:
        scale = 2000 / w
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        logger.info(f"Upscaled image for OCR: {w}x{h} → {new_w}x{new_h}")

    logger.info("Running OCR on image...")
    result = ocr.ocr(image)

    # Handle new PaddleOCR dict-format response
    # Format: dict with keys: rec_texts, rec_scores, rec_polys, dt_polys, rec_boxes
    if not result:
        logger.warning("No text detected in image")
        return []

    # New PaddleOCR returns a dict directly (not wrapped in a list)
    if isinstance(result, dict):
        ocr_result = result
    elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
        ocr_result = result[0]
    elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], list):
        # Old format: [[[bbox, (text, confidence)], ...]]
        logger.info("Using legacy PaddleOCR output format")
        return _parse_legacy_result(result[0])
    else:
        logger.warning(f"Unknown OCR result format: {type(result)}")
        return []

    # Parse new dict format with parallel arrays
    rec_texts = ocr_result.get("rec_texts", [])
    rec_scores = ocr_result.get("rec_scores", [])
    rec_polys = ocr_result.get("rec_polys", ocr_result.get("dt_polys", []))

    if not rec_texts:
        logger.warning("No recognized text in OCR result")
        return []

    logger.info(f"OCR detected {len(rec_texts)} text lines")

    text_blocks = []
    for i, text in enumerate(rec_texts):
        confidence = rec_scores[i] if i < len(rec_scores) else 0.0
        polys = rec_polys[i] if i < len(rec_polys) else None

        # Scale coordinates back if image was upscaled
        if scale > 1.0:
            if polys is not None and len(polys) >= 4:
                polys = [[p[0] / scale, p[1] / scale] for p in polys]

        # Convert polygon to standard bbox format [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        if polys is not None and len(polys) >= 4:
            bbox = [[float(p[0]), float(p[1])] for p in polys]
            poly_array = np.array(polys)
            center_x = float(np.mean(poly_array[:, 0]))
            center_y = float(np.mean(poly_array[:, 1]))
        else:
            bbox = [[0, 0], [0, 0], [0, 0], [0, 0]]
            center_x, center_y = 0.0, 0.0

        # Apply text corrections for common OCR misreads
        text = correct_ocr_text(text)

        text_blocks.append({
            "text": text,
            "confidence": round(float(confidence), 4),
            "bbox": bbox,
            "center": (center_x, center_y),
        })

    logger.info(f"Extracted {len(text_blocks)} text blocks")
    logger.debug(f"Sample text block: {text_blocks[0] if text_blocks else 'None'}")
    return text_blocks


def _parse_legacy_result(lines: list) -> List[Dict[str, Any]]:
    """Parse old PaddleOCR format: [[bbox, (text, confidence)], ...].

    Args:
        lines: List of [bbox, (text, confidence)] pairs.

    Returns:
        Standardized text blocks list.
    """
    text_blocks = []
    for line in lines:
        bbox = line[0]
        text = line[1][0]
        confidence = line[1][1]

        bbox_array = np.array(bbox)
        center_x = float(np.mean(bbox_array[:, 0]))
        center_y = float(np.mean(bbox_array[:, 1]))

        text_blocks.append({
            "text": text,
            "confidence": round(float(confidence), 4),
            "bbox": [[float(p[0]), float(p[1])] for p in bbox],
            "center": (center_x, center_y),
        })

    return text_blocks


def merge_text_blocks(
    text_blocks: List[Dict[str, Any]],
    line_tolerance: float = 12.0,
    x_gap_threshold: float = None,
) -> List[Dict[str, Any]]:
    """Merge text blocks into table-aware groups.

    Detects table structure: groups blocks by row (y) then column (x),
    so text in the same cell becomes one line, and different cells
    become separate lines.

    Args:
        text_blocks: List of text blocks from extract_text().
        line_tolerance: Vertical pixel tolerance for same-line grouping.
        x_gap_threshold: Maximum horizontal gap within a cell. If None,
            auto-detected from the data.

    Returns:
        List of merged text blocks.
    """
    if not text_blocks:
        return []

    # Auto-detect x-gap threshold from the data if not provided
    if x_gap_threshold is None:
        x_gap_threshold = _detect_column_gap(text_blocks)

    # Sort by y (top to bottom), then x (left to right)
    sorted_blocks = sorted(
        text_blocks,
        key=lambda b: (b["center"][1], b["center"][0])
    )

    # Step 1: Group into rows (same y-level)
    rows = []
    current_row = [sorted_blocks[0]]
    row_y = sorted_blocks[0]["center"][1]

    for block in sorted_blocks[1:]:
        if abs(block["center"][1] - row_y) <= line_tolerance:
            current_row.append(block)
        else:
            rows.append(current_row)
            current_row = [block]
            row_y = block["center"][1]
    rows.append(current_row)

    # Step 2: Within each row, group by column (x-position)
    merged = []
    for row in rows:
        # Sort row by x
        row.sort(key=lambda b: b["center"][0])

        # Group into cells: split when x-gap exceeds threshold
        cells = []
        current_cell = [row[0]]

        for block in row[1:]:
            prev_right = max(p[0] for p in current_cell[-1]["bbox"])
            block_left = min(p[0] for p in block["bbox"])
            x_gap = block_left - prev_right

            if x_gap <= x_gap_threshold:
                current_cell.append(block)
            else:
                cells.append(current_cell)
                current_cell = [block]
        cells.append(current_cell)

        # Merge each cell into one text block
        for cell in cells:
            merged.append(_merge_group(cell))

    logger.info(f"Merged {len(text_blocks)} blocks into {len(merged)} cells "
                f"({len(rows)} rows, x_gap={x_gap_threshold:.0f}px)")
    return merged


def _detect_column_gap(text_blocks: List[Dict[str, Any]]) -> float:
    """Auto-detect the x-gap threshold between table columns.

    Analyzes gaps between all text blocks on the same y-level
    and finds the natural split between within-cell gaps and
    between-column gaps.

    Args:
        text_blocks: List of text blocks.

    Returns:
        Detected x-gap threshold in pixels.
    """
    if len(text_blocks) < 2:
        return 200.0

    # Collect all x-gaps between adjacent blocks on the same y-level
    sorted_blocks = sorted(
        text_blocks,
        key=lambda b: (b["center"][1], b["center"][0])
    )

    gaps = []
    prev_y = sorted_blocks[0]["center"][1]
    prev_right = max(p[0] for p in sorted_blocks[0]["bbox"])

    for block in sorted_blocks[1:]:
        cy = block["center"][1]
        block_left = min(p[0] for p in block["bbox"])

        if abs(cy - prev_y) <= 15:
            gap = block_left - prev_right
            if gap > 0:
                gaps.append(gap)

        prev_y = cy
        prev_right = max(p[0] for p in block["bbox"])

    if not gaps:
        return 200.0

    # Find the midpoint between the two clusters: small gaps (within cell)
    # and large gaps (between columns). Use Otsu-like threshold.
    gaps = sorted(gaps)
    median_gap = gaps[len(gaps) // 2]

    # Separate small and large gaps
    small_gaps = [g for g in gaps if g < median_gap * 1.5]
    large_gaps = [g for g in gaps if g >= median_gap * 1.5]

    if not large_gaps:
        return min(median_gap * 2, 300.0)

    if not small_gaps:
        return median_gap

    # Threshold = midpoint between max small gap and min large gap
    threshold = (max(small_gaps) + min(large_gaps)) / 2

    # Clamp to reasonable range (stricter: prefer splitting over merging)
    threshold = max(40.0, min(threshold, 250.0))

    logger.info(
        f"Auto-detected column gap: {threshold:.0f}px "
        f"(small gaps: {len(small_gaps)}, large gaps: {len(large_gaps)})"
    )
    return float(threshold)


def _merge_group(group: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge a group of text blocks (same line) into one block.

    Args:
        group: List of text blocks on the same line.

    Returns:
        Single merged text block.
    """
    # Combine text in left-to-right order
    sorted_group = sorted(group, key=lambda b: b["center"][0])
    merged_text = " ".join(b["text"] for b in sorted_group)

    # Average confidence
    avg_confidence = float(np.mean([b["confidence"] for b in group]))

    # Compute bounding box that encompasses all blocks
    all_points = np.vstack([np.array(b["bbox"]) for b in group])
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    merged_bbox = [
        [min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]
    ]

    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    return {
        "text": merged_text,
        "confidence": round(avg_confidence, 4),
        "bbox": merged_bbox,
        "center": (float(center_x), float(center_y)),
    }


def get_full_text(text_blocks: List[Dict[str, Any]]) -> str:
    """Get the complete extracted text as a single string.

    Useful for feeding to translation APIs that work on full text.

    Args:
        text_blocks: List of text blocks.

    Returns:
        Full extracted text with newlines between blocks.
    """
    # Sort by vertical position (top to bottom)
    sorted_blocks = sorted(
        text_blocks, key=lambda b: (b["center"][1], b["center"][0])
    )

    lines = []
    current_y = None

    for block in sorted_blocks:
        y = block["center"][1]
        if current_y is None or abs(y - current_y) > 5:
            lines.append(block["text"])
            current_y = y
        else:
            # Same line, append with space
            lines[-1] += " " + block["text"]

    return "\n".join(lines)


# ─── OCR Text Correction ─────────────────────────────────────

# Common OCR misreads → correct form (case-insensitive matching)
_OCR_CORRECTIONS = {
    # Common fabric/garment terms
    "abric": "Fabric",
    "abnc": "Fabric",
    "Styte": "Style",
    "Styte Name": "Style Name",
    "Style Nam": "Style Name",
    "Stylo Name": "Style Name",
    "Colorways": "Colorways",
    "Coiorways": "Colorways",
    "Cottor": "Cotton",
    "Cotion": "Cotton",
    "Polyster": "Polyester",
    "Polysster": "Polyester",
    "Hempn": "Hemp",
    "Intertacing": "Interfacing",
    "Fusable": "Fusible",

    # Brand/style terms
    "Design pack imag": "Design pack image",

}


def correct_ocr_text(text: str) -> str:
    """Apply known corrections to common OCR misreads for tech pack terms.

    Uses fuzzy matching to correct misread words against a dictionary
    of expected garment industry terms.

    Args:
        text: OCR-recognized text string.

    Returns:
        Corrected text string.
    """
    if not text or not text.strip():
        return text

    # Try exact match first (case-insensitive)
    text_original = text
    text_lower = text.lower().strip()

    if text_lower in _OCR_CORRECTIONS:
        return _OCR_CORRECTIONS[text_lower]

    # Try fuzzy correction on each word
    words = text.split()
    corrected_words = []
    for word in words:
        corrected = _fuzzy_correct_word(word)
        corrected_words.append(corrected)

    corrected_text = " ".join(corrected_words)

    # Clean up multiple spaces
    corrected_text = " ".join(corrected_text.split())

    if corrected_text != text_original:
        logger.debug(f"OCR corrected: '{text_original}' → '{corrected_text}'")

    return corrected_text


def _fuzzy_correct_word(word: str) -> str:
    """Try to correct a single word using known terms.

    Args:
        word: Single word to correct.

    Returns:
        Corrected word, or original if no match.
    """
    word_lower = word.lower().strip()

    # Exact match
    if word_lower in _OCR_CORRECTIONS:
        return _OCR_CORRECTIONS[word_lower]

    # Fuzzy match: check edit distance against known keys
    best_match = None
    best_score = 999

    for known in _OCR_CORRECTIONS:
        known_lower = known.lower()
        distance = _levenshtein(word_lower, known_lower)
        # Allow 1-2 char difference depending on word length
        max_dist = 1 if len(word_lower) <= 4 else 2
        max_dist = 0 if len(word_lower) <= 2 else max_dist

        if distance <= max_dist and distance < best_score:
            best_score = distance
            best_match = known

    if best_match:
        # Preserve capitalization pattern of original
        if word[0].isupper() if word else False:
            return _OCR_CORRECTIONS[best_match]
        return _OCR_CORRECTIONS[best_match]

    return word


def _levenshtein(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings.

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        Edit distance (integer).
    """
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)

    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row

    return prev_row[-1]
