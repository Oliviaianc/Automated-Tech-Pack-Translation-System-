"""Section locator module for finding the "Design Pack" sub-image
within a tech pack image.

Tech packs typically embed a photo/sketch labeled "Design pack image"
(usually in the upper-right area). This module detects the actual
image region (the embedded photo), not just text near the label.
"""

import re
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from .utils import logger


def find_design_pack_section(
    text_blocks: List[Dict[str, Any]],
    image_path: str = None,
    keywords: List[str] = None,
    expansion_ratio: float = 0.15,
    fallback_top_ratio: float = 0.3,
) -> Optional[Dict[str, Any]]:
    """Find the "Design Pack" section among extracted text blocks.

    Strategy:
    1. Search for exact keyword matches (case-insensitive)
    2. If found, define section as text blocks near the keyword
    3. If not found, use spatial heuristics (top portion of image)

    Args:
        text_blocks: List of text blocks from OCR extraction.
        keywords: List of keywords to search for.
        expansion_ratio: How much to expand the section (vertically)
            around the found keyword.
        fallback_top_ratio: If keyword not found, search within
            this ratio of the image height from the top.

    Returns:
        Dictionary with section information:
        - found: Whether the section was found
        - method: "keyword" or "fallback"
        - blocks: Text blocks belonging to the section
        - bbox: Section bounding box (if applicable)
        - header_text: The matched header text (if keyword method)
    """
    if keywords is None:
        keywords = [
            "design pack image",
        ]

    if not text_blocks:
        logger.warning("No text blocks provided for section detection")
        return None

    # Strategy 1: Keyword search
    result = _search_by_keyword(text_blocks, keywords, expansion_ratio)
    if result:
        logger.info(f"Design pack section found via keyword: '{result['header_text']}'")
        return result

    # Strategy 2: Fallback - spatial heuristic
    logger.info("Keyword not found; using fallback spatial heuristic")
    result = _search_by_position(text_blocks, fallback_top_ratio)
    if result:
        logger.info("Design pack section estimated via position heuristic")
        return result

    logger.warning("Could not locate design pack section")
    return None


def _detect_embedded_images(image_path: str) -> List[Dict[str, Any]]:
    """Detect embedded photo/sketch regions in a tech pack image.

    Embedded images (photos, sketches) have different characteristics
    than the surrounding white background with text:
    - Larger continuous non-white regions
    - Sharp boundaries (rectangular)
    - Higher color variance

    Args:
        image_path: Path to the tech pack image.

    Returns:
        List of detected image regions, each with x, y, w, h, area, center.
    """
    image = cv2.imread(image_path)
    if image is None:
        return []

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dilated = cv2.dilate(binary, kernel, iterations=3)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = w * h * 0.02
    max_area = w * h * 0.95

    regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, cw, ch = cv2.boundingRect(contour)
        bbox_area = cw * ch
        rectangularity = area / bbox_area if bbox_area > 0 else 0

        roi = binary[y:y+ch, x:x+cw]
        density = np.sum(roi > 0) / (cw * ch) if cw * ch > 0 else 0

        if rectangularity > 0.3 and density > 0.05:
            regions.append({
                "x": int(x),
                "y": int(y),
                "w": int(cw),
                "h": int(ch),
                "area": float(area),
                "density": float(density),
                "rectangularity": float(rectangularity),
                "center": (float(x + cw / 2), float(y + ch / 2)),
            })

    regions.sort(key=lambda r: r["area"], reverse=True)
    return regions


def _find_nearest_region(
    text_center: Tuple[float, float],
    regions: List[Dict[str, Any]],
    max_distance: float = None,
) -> Optional[Dict[str, Any]]:
    """Find the image region nearest to a text label.

    Prefers regions to the RIGHT of the text (photo/sketch is
    typically placed to the right of "design pack image" label).

    Args:
        text_center: (cx, cy) of the keyword text.
        regions: List of detected image regions.
        max_distance: Maximum allowed distance.

    Returns:
        The nearest matching region, or None.
    """
    if not regions:
        return None

    best_region = None
    best_score = float("inf")

    tx, ty = text_center

    for region in regions:
        rx, ry = region["center"]
        distance = np.sqrt((tx - rx) ** 2 + (ty - ry) ** 2)

        diag = np.sqrt(region["w"] ** 2 + region["h"] ** 2)
        threshold = max_distance if max_distance else diag * 1.5

        if distance < threshold and distance < best_score:
            best_score = distance
            best_region = region

    return best_region


def _build_result(
    method: str,
    text_blocks: List[Dict[str, Any]],
    image_region: Dict[str, Any],
    header_text: str = None,
    header_position: Tuple[float, float] = None,
) -> Dict[str, Any]:
    """Build a standardized section result from an image region.

    Args:
        method: Detection method name.
        text_blocks: All OCR text blocks.
        image_region: The detected image region dict.
        header_text: Matched keyword text.
        header_position: Position of the matched keyword.

    Returns:
        Standardized section result dict.
    """
    rx, ry, rw, rh = image_region["x"], image_region["y"], image_region["w"], image_region["h"]

    # Find text blocks that fall within or near this image region
    margin = 20  # pixels
    section_blocks = []
    for b in text_blocks:
        bx, by = b["center"]
        if (rx - margin <= bx <= rx + rw + margin and
                ry - margin <= by <= ry + rh + margin):
            section_blocks.append(b)

    section_blocks.sort(key=lambda b: (b["center"][1], b["center"][0]))

    # Build bounding box (4 corners)
    bbox = [
        [float(rx), float(ry)],
        [float(rx + rw), float(ry)],
        [float(rx + rw), float(ry + rh)],
        [float(rx), float(ry + rh)],
    ]

    return {
        "found": True,
        "method": method,
        "blocks": section_blocks,
        "header_text": header_text,
        "header_position": header_position,
        "bounding_box": bbox,
        "image_region": {
            "x": rx,
            "y": ry,
            "w": rw,
            "h": rh,
        },
    }


# ─── Legacy text-only methods (kept as fallbacks) ────────────

def _search_by_keyword(
    text_blocks: List[Dict[str, Any]],
    keywords: List[str],
    expansion_ratio: float = 0.15,
) -> Optional[Dict[str, Any]]:
    """Fallback: text-only keyword search."""
    for keyword in keywords:
        pattern = re.compile(re.escape(keyword), re.IGNORECASE)
        for block in text_blocks:
            if pattern.search(block["text"]):
                header_y = block["center"][1]
                all_y = [b["center"][1] for b in text_blocks]
                y_range = max(all_y) - min(all_y) if all_y else 1
                search_window = y_range * (0.5 + expansion_ratio)
                y_min = header_y - y_range * 0.05
                y_max = header_y + search_window
                section_blocks = [
                    b for b in text_blocks
                    if y_min <= b["center"][1] <= y_max
                ]
                section_blocks.sort(key=lambda b: (b["center"][1], b["center"][0]))
                return {
                    "found": True,
                    "method": "keyword_text_only",
                    "blocks": section_blocks,
                    "header_text": block["text"],
                    "header_position": block["center"],
                    "bounding_box": _compute_bbox(section_blocks),
                    "image_region": None,
                }
    return None


def _search_by_position(
    text_blocks: List[Dict[str, Any]],
    top_ratio: float = 0.3,
) -> Optional[Dict[str, Any]]:
    """Fallback: top-portion text blocks."""
    if not text_blocks:
        return None
    all_y = [b["center"][1] for b in text_blocks]
    y_min, y_max = min(all_y), max(all_y)
    threshold_y = y_min + (y_max - y_min) * top_ratio
    section_blocks = [b for b in text_blocks if b["center"][1] <= threshold_y]
    if not section_blocks:
        return None
    section_blocks.sort(key=lambda b: (b["center"][1], b["center"][0]))
    return {
        "found": True,
        "method": "fallback_position",
        "blocks": section_blocks,
        "header_text": None,
        "header_position": None,
        "bounding_box": _compute_bbox(section_blocks),
        "image_region": None,
    }


def _compute_bbox(blocks: List[Dict[str, Any]]) -> Optional[List[List[float]]]:
    """Compute overall bounding box for a group of text blocks."""
    if not blocks:
        return None
    all_points = np.vstack([np.array(b["bbox"]) for b in blocks])
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    return [
        [float(min_x), float(min_y)],
        [float(max_x), float(min_y)],
        [float(max_x), float(max_y)],
        [float(min_x), float(max_y)],
    ]


def classify_text_types(
    text_blocks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Classify text blocks by content type.

    Categories:
    - measurement: Contains numbers with units (cm, mm, in, etc.)
    - code: Looks like a style/code number
    - care_label: Care instruction text
    - garment_term: Contains known garment terminology
    - general: General descriptive text
    """
    measurement_pattern = re.compile(
        r'\d+\.?\d*\s*(cm|mm|in|inch|inches|m|\"|\')',
        re.IGNORECASE,
    )
    code_pattern = re.compile(r'\b[A-Z]{2,6}[-_]\d{2,8}\b')
    care_patterns = [
        re.compile(p, re.IGNORECASE)
        for p in [
            r'wash', r'dry', r'iron', r'bleach', r'tumble',
            r'dryclean', r'dry clean', r'care', r'machine wash',
        ]
    ]
    garment_terms = {
        'seam', 'collar', 'cuff', 'hem', 'pocket', 'zipper',
        'button', 'fabric', 'lining', 'stitch', 'placket',
        'yoke', 'dart', 'notch', 'grain', 'label', 'size',
        'measurement', 'tolerance', 'sample', 'design',
    }

    for block in text_blocks:
        text = block["text"].lower().strip()
        if measurement_pattern.search(text):
            block["category"] = "measurement"
        elif code_pattern.search(text):
            block["category"] = "code"
        elif any(p.search(text) for p in care_patterns):
            block["category"] = "care_label"
        elif any(term in text for term in garment_terms):
            block["category"] = "garment_term"
        else:
            block["category"] = "general"

    categories = {}
    for b in text_blocks:
        cat = b.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1
    logger.info(f"Text classification: {categories}")

    return text_blocks
