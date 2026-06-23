"""Post-processing module for formatting OCR and translation output.

Handles:
- Output formatting (JSON, CSV)
- Annotated image generation (overlay translations on original)
- Result structuring for downstream consumption
"""

import json
import csv
import os
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from .utils import logger, ensure_dir, draw_text_cv2


def format_as_json(
    text_blocks: List[Dict[str, Any]],
    section_info: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Format OCR and translation results as a structured JSON document.

    Args:
        text_blocks: List of text blocks from OCR with translations.
        section_info: Section detection result from section_locator.
        output_path: If provided, write JSON to this file path.
        image_path: Original image path for metadata.

    Returns:
        Structured result dictionary.
    """
    result = {
        "metadata": {
            "processed_at": datetime.now().isoformat(),
            "source_image": image_path or "unknown",
            "total_text_blocks": len(text_blocks),
            "translated_blocks": sum(
                1 for b in text_blocks if b.get("translated_text")
            ),
        },
        "design_pack_section": None,
        "all_text": [],
    }

    # Add section info if available
    if section_info:
        section_blocks = section_info.get("blocks", [])
        result["design_pack_section"] = {
            "found": section_info.get("found", False),
            "method": section_info.get("method", "unknown"),
            "header_text": section_info.get("header_text"),
            "block_count": len(section_blocks),
            "text": [b.get("text", "") for b in section_blocks],
            "translations": [b.get("translated_text", "") for b in section_blocks],
        }

    # Add all text blocks with translations
    for block in text_blocks:
        entry = {
            "text": block.get("text", ""),
            "translated_text": block.get("translated_text", ""),
            "confidence": block.get("confidence", 0.0),
            "category": block.get("category", "general"),
            "position": {
                "center_x": block.get("center", (0, 0))[0],
                "center_y": block.get("center", (0, 0))[1],
                "bbox": block.get("bbox", []),
            },
        }
        result["all_text"].append(entry)

    # Write to file if requested
    if output_path:
        ensure_dir(os.path.dirname(output_path) or ".")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info(f"JSON output written to: {output_path}")

    return result


def format_as_csv(
    text_blocks: List[Dict[str, Any]],
    output_path: str,
) -> str:
    """Format results as a CSV file.

    Args:
        text_blocks: Text blocks with translations.
        output_path: Path to write CSV file.

    Returns:
        Path to the written CSV file.
    """
    ensure_dir(os.path.dirname(output_path) or ".")

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Original Text", "Translated Text", "Confidence",
            "Category", "Center X", "Center Y",
        ])

        for block in text_blocks:
            writer.writerow([
                block.get("text", ""),
                block.get("translated_text", ""),
                block.get("confidence", 0.0),
                block.get("category", "general"),
                block.get("center", (0, 0))[0],
                block.get("center", (0, 0))[1],
            ])

    logger.info(f"CSV output written to: {output_path}")
    return output_path


def _estimate_bg_color(image: "np.ndarray", bbox: list) -> tuple:
    """Estimate the background color around a text region.

    Samples pixels just outside the bounding box to determine
    the local background color.

    Args:
        image: OpenCV BGR image.
        bbox: Bounding box [[x1,y1], [x2,y2], [x3,y3], [x4,y4]].

    Returns:
        BGR color tuple (int, int, int).
    """
    h, w = image.shape[:2]
    x1 = max(0, int(bbox[0][0]) - 3)
    y1 = max(0, int(bbox[0][1]) - 3)
    x2 = min(w, int(bbox[2][0]) + 3)
    y2 = min(h, int(bbox[2][1]) + 3)

    # Sample a thin border around the bounding box
    samples = []
    # Top edge
    if y1 > 0:
        samples.append(image[y1-1:y1, x1:x2])
    # Bottom edge
    if y2 < h:
        samples.append(image[y2:y2+1, x1:x2])
    # Left edge
    if x1 > 0:
        samples.append(image[y1:y2, x1-1:x1])
    # Right edge
    if x2 < w:
        samples.append(image[y1:y2, x2:x2+1])

    if samples:
        all_samples = np.vstack([s.reshape(-1, 3) for s in samples])
        bg = np.median(all_samples, axis=0).astype(int)
        return (int(bg[0]), int(bg[1]), int(bg[2]))

    return (255, 255, 255)  # Default white


def _fit_font_size(text: str, max_width: int, max_height: int,
                   min_size: int = 6, max_size: int = 24) -> int:
    """Find the largest font size that fits text within given dimensions.

    Args:
        text: Text string to fit.
        max_width: Maximum allowed width in pixels.
        max_height: Maximum allowed height in pixels.
        min_size: Minimum font size to try.
        max_size: Maximum font size to try.

    Returns:
        Optimal font size.
    """
    from .utils import get_chinese_font
    from PIL import Image, ImageDraw

    # Binary search for optimal font size
    lo, hi = min_size, max_size
    best = lo

    while lo <= hi:
        mid = (lo + hi) // 2
        font = get_chinese_font(mid)
        if font is None:
            return max_size

        # Measure text
        tmp = Image.new("RGB", (max_width * 2, max_height * 2))
        draw = ImageDraw.Draw(tmp)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        if tw <= max_width and th <= max_height:
            best = mid
            lo = mid + 1  # Try larger
        else:
            hi = mid - 1  # Too big

    return best


def generate_annotated_image(
    image_path: str,
    text_blocks: List[Dict[str, Any]],
    output_path: str,
    section_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a combined image: original on top, Chinese translation below.

    The original image is kept completely unchanged. Below it, a translated
    version shows Chinese text at the same positions as the original English.

    Args:
        image_path: Path to the original image.
        text_blocks: Text blocks with OCR text and translations.
        output_path: Path to write the annotated image.
        section_info: Optional section detection info to highlight.

    Returns:
        Path to the annotated image.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        logger.error("OpenCV required for image annotation")
        return ""

    original = cv2.imread(image_path)
    if original is None:
        logger.error(f"Could not load image: {image_path}")
        return ""

    h, w = original.shape[:2]

    # Build text-only translation table: EN | ZH, in original layout order
    # Sort blocks by reading order: top-to-bottom, left-to-right
    sorted_blocks = sorted(
        text_blocks,
        key=lambda b: (round(b["center"][1] / 20) * 20, b["center"][0])
    )

    # Calculate table dimensions
    font_size = 12
    line_height = 18
    padding = 10
    col1_w = int(w * 0.55)  # English column (wider)
    col2_w = int(w * 0.38)  # Chinese column
    gap = int(w * 0.02)     # Gap between columns
    table_w = col1_w + gap + col2_w

    # Build translation table rows — show all extracted text
    rows = []
    for block in sorted_blocks:
        original_text = block.get("text", "").strip()
        translated = block.get("translated_text", "").strip()

        # Skip empty blocks
        if not original_text:
            continue

        # Use translation if different from original, otherwise show "-"
        # (measurements/codes aren't translated, so they show as unchanged)
        if translated and translated != original_text:
            text_zh = translated
        elif translated == original_text:
            text_zh = original_text  # Same in both languages
        else:
            text_zh = original_text

        text_en = original_text
        rows.append((text_en, text_zh))

    table_h = len(rows) * line_height + padding * 2

    # Create translated canvas
    canvas_h = max(table_h + 60, h)
    translated_canvas = np.ones((canvas_h, w, 3), dtype=np.uint8) * 255

    # Draw column headers
    header_y = padding
    draw_text_cv2(translated_canvas, "English", (padding, header_y),
                  font_size=14, color=(100, 100, 100), bg_color=None)
    draw_text_cv2(translated_canvas, "Chinese", (padding + col1_w + gap, header_y),
                  font_size=14, color=(100, 100, 100), bg_color=None)

    # Divider line
    div_y = header_y + 22
    cv2.line(translated_canvas, (0, div_y), (w, div_y), (200, 200, 200), 1)

    # Draw rows
    for i, (text_en, text_zh) in enumerate(rows):
        row_y = div_y + padding + i * line_height

        # Truncate long text
        from .utils import get_chinese_font
        font = get_chinese_font(11)
        if font:
            from PIL import ImageDraw, Image
            tmp = Image.new("RGB", (1, 1))
            tmp_draw = ImageDraw.Draw(tmp)

        # English (left)
        draw_text_cv2(translated_canvas, text_en, (padding, row_y),
                      font_size=11, color=(0, 0, 0), bg_color=None)

        # Chinese (right)
        draw_text_cv2(translated_canvas, text_zh, (padding + col1_w + gap, row_y),
                      font_size=11, color=(0, 0, 0), bg_color=None)

    # Add section headers and combine
    header_h = 40
    sep = 10
    total_h = header_h + h + sep + header_h + translated_canvas.shape[0]
    combined = np.ones((total_h, w, 3), dtype=np.uint8) * 245

    # "Original" header
    combined[0:header_h, :] = (230, 230, 230)
    draw_text_cv2(combined, "Original (English)", (10, 8),
                  font_size=18, color=(50, 50, 50), bg_color=(230, 230, 230))

    # Original image
    combined[header_h:header_h + h, 0:w] = original

    # "Translated" header
    trans_y = header_h + h + sep
    combined[trans_y:trans_y + header_h, :] = (230, 230, 230)
    draw_text_cv2(combined, "Translation Table (English → Chinese)", (10, trans_y + 8),
                  font_size=18, color=(50, 50, 50), bg_color=(230, 230, 230))

    # Translated table
    th = translated_canvas.shape[0]
    combined[trans_y + header_h:trans_y + header_h + th, 0:w] = translated_canvas

    # Save
    ensure_dir(os.path.dirname(output_path) or ".")
    cv2.imwrite(output_path, combined)
    logger.info(f"Combined image saved to: {output_path}")

    return output_path


def create_summary(
    text_blocks: List[Dict[str, Any]],
    section_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a human-readable summary of the translation results.

    Args:
        text_blocks: Text blocks with translations.
        section_info: Section detection info.

    Returns:
        Formatted summary string.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("TECH PACK TRANSLATION SUMMARY")
    lines.append("=" * 60)

    # Statistics
    total = len(text_blocks)
    translated = sum(1 for b in text_blocks if b.get("translated_text"))
    avg_conf = (
        sum(b.get("confidence", 0) for b in text_blocks) / total
        if total > 0 else 0
    )

    lines.append(f"\nTotal text blocks detected: {total}")
    lines.append(f"Blocks translated: {translated}")
    lines.append(f"Average OCR confidence: {avg_conf:.1%}")

    # Section info
    if section_info:
        lines.append(f"\nDesign Pack Section: {'Found' if section_info.get('found') else 'Not found'}")
        if section_info.get("method"):
            lines.append(f"  Detection method: {section_info['method']}")
        if section_info.get("header_text"):
            lines.append(f"  Header: \"{section_info['header_text']}\"")
        lines.append(f"  Section blocks: {len(section_info.get('blocks', []))}")

    # Category breakdown
    categories = {}
    for b in text_blocks:
        cat = b.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1
    lines.append(f"\nText categories: {categories}")

    # Sample translations
    lines.append("\n" + "-" * 60)
    lines.append("SAMPLE TRANSLATIONS (first 10):")
    lines.append("-" * 60)

    for i, block in enumerate(text_blocks[:10]):
        original = block.get("text", "")
        translated = block.get("translated_text", "")
        if translated and translated != original:
            lines.append(f"  EN: {original}")
            lines.append(f"  ZH: {translated}")
            lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)
