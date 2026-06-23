"""Main entry point for Tech Pack Translator.

CLI usage: python3 -m src.main --input techpack_img.png --output result.json
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional

import click

from .utils import load_config, logger, ensure_dir, get_project_root, setup_logging, draw_text_cv2
from .preprocessing import preprocess
from .ocr import extract_text, merge_text_blocks, get_full_text
from .section_locator import find_design_pack_section, classify_text_types
from .translator import create_translator
from .postprocessing import (
    format_as_json,
    format_as_csv,
    generate_annotated_image,
    create_summary,
)


# Add project root to path so we can run as module
PROJECT_ROOT = get_project_root()
sys.path.insert(0, str(PROJECT_ROOT))


def process_image(
    image_path: str,
    config: dict = None,
    output_dir: str = None,
    output_format: str = "json",
    save_annotated: bool = True,
) -> dict:
    """Run the full tech pack translation pipeline on an image.

    This is the core pipeline that:
    1. Preprocesses the image
    2. Runs OCR to extract text
    3. Locates the "design pack" section
    4. Classifies text by type
    5. Translates text to Chinese
    6. Formats and saves output

    Args:
        image_path: Path to the tech pack image.
        config: Configuration dictionary.
        output_dir: Directory for output files.
        output_format: Output format ("json" or "csv").
        save_annotated: Whether to generate an annotated image.

    Returns:
        Result dictionary with all processing output.
    """
    if config is None:
        config = load_config()
        logger.info("config: {}".format(config))
    if output_dir is None:
        output_config = config.get("output", {})
        output_dir = output_config.get("output_dir", "output")

    ensure_dir(output_dir)

    logger.info(f"Processing: {image_path}")
    logger.info("=" * 60)

    # Get base name early (used for output files)
    base_name = Path(image_path).stem

    # Step 1: Preprocess the image (for inspection only)
    logger.info("Step 1/6: Preprocessing image...")
    processed_image = preprocess(image_path, config)

    # Save the preprocessed image for inspection
    preprocessed_path = os.path.join(output_dir, f"{base_name}_preprocessed.png")
    cv2.imwrite(preprocessed_path, processed_image)
    logger.info(f"Saved preprocessed image to: {preprocessed_path}")

    # Step 1.7: Detect "design pack image" sub-image and mask it black
    original_image = cv2.imread(image_path)
    sub_image_bbox = _detect_and_mask_sub_image(original_image, config, output_dir, base_name)

    # Step 2: OCR - Extract text (masked sub-image won't produce false text)
    logger.info("Step 2/6: Running OCR text extraction...")
    text_blocks = extract_text(original_image, config)

    if not text_blocks:
        logger.warning("No text found in image. Exiting.")
        return {"error": "No text detected", "text_blocks": []}

    # Merge fragmented text blocks (auto-detect column gaps by default)
    merge_config = config.get("merge", {})
    x_gap = merge_config.get("x_gap_threshold", 0) or None
    text_blocks = merge_text_blocks(text_blocks, x_gap_threshold=x_gap)
    logger.info(f"Text: {get_full_text(text_blocks)}...")
    # Step 3: Locate design pack section
    logger.info("Step 3/6: Locating design pack section...")
    section_config = config.get("section_detection", {})
    section_info = find_design_pack_section(
        text_blocks,
        image_path=image_path,
        keywords=section_config.get("keywords"),
        expansion_ratio=section_config.get("expansion_ratio", 0.15),
        fallback_top_ratio=section_config.get("fallback_top_ratio", 0.3),
    )

    # Save section-highlighted image for verification
    section_path = _save_section_highlight(
        image_path, text_blocks, section_info, output_dir
    )

    # Step 4: Classify text types
    logger.info("Step 4/6: Classifying text types...")
    text_blocks = classify_text_types(text_blocks)
    
    # Step 5: Translate
    logger.info("Step 5/6: Translating text to Chinese...")
    translator = create_translator(config)
    text_blocks = translator.translate_blocks(text_blocks)

    # Step 6: Format and save output
    logger.info("Step 6/6: Formatting output...")

    result = {}

    # JSON output
    if output_format == "json":
        json_path = os.path.join(output_dir, f"{base_name}_result.json")
        result = format_as_json(
            text_blocks,
            section_info=section_info,
            output_path=json_path,
            image_path=image_path,
        )

    # CSV output
    if output_format == "csv":
        csv_path = os.path.join(output_dir, f"{base_name}_result.csv")
        format_as_csv(text_blocks, output_path=csv_path)

    # Annotated image
    if save_annotated:
        annotated_path = os.path.join(
            output_dir, f"{base_name}_annotated.png"
        )
        generate_annotated_image(
            image_path,
            text_blocks,
            output_path=annotated_path,
            section_info=section_info,
        )

    # Print summary
    summary = create_summary(text_blocks, section_info)
    logger.info("\n" + summary)

    return result


def _detect_and_mask_sub_image(
    image: np.ndarray,
    config: dict,
    output_dir: str,
    base_name: str,
) -> Optional[dict]:
    """Detect the sub-image above 'design pack image' label and mask it black.

    1. Run a quick OCR to find 'design pack image' text position
    2. Search the area above the text for the largest non-white region
    3. Mask that region black so OCR skips it
    4. Save a highlight image for verification

    Args:
        image: Original BGR image (modified in place).
        config: Configuration.
        output_dir: Output directory.
        base_name: Base name for output files.

    Returns:
        Sub-image bounding box dict {x, y, w, h} or None.
    """
    h, w = image.shape[:2]

    # Step A: Quick OCR to find "design pack image" text
    from .ocr import extract_text as ocr_extract
    quick_blocks = ocr_extract(image, config)

    label_pos = None
    for block in quick_blocks:
        if "design pack image" in block["text"].lower():
            label_pos = (block["center"][0], block["center"][1])
            logger.info(f"Found 'design pack image' label at {label_pos}")
            break

    if label_pos is None:
        logger.info("'design pack image' label not found; no sub-image to mask")
        return None

    lx, ly = label_pos

    # Step B: Search area ABOVE and RIGHT of the label for the sub-image
    # Use a generous search window — the photo can be large
    search_x1 = max(int(lx - w * 0.18), 0)  # Well left of label
    search_x2 = w  # All the way to right edge
    search_y1 = 0+3  # From top of image
    search_y2 = int(ly - 10)  # Just above the label

    if search_y2 <= search_y1:
        logger.warning("Search window too small; skipping sub-image detection")
        return None

    # Extract search region
    roi = image[search_y1:search_y2, search_x1:search_x2]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Find ALL non-white pixels (not just largest connected component)
    _, binary = cv2.threshold(roi_gray, 253, 255, cv2.THRESH_BINARY_INV)

    logger.info(
        f"Search ROI: {search_x1}-{search_x2}, {search_y1}-{search_y2}, "
        f"size {roi.shape[1]}x{roi.shape[0]}, "
        f"non-white pixels: {np.sum(binary > 0)}"
    )

    # Get bounding box of ALL non-white content
    non_white_coords = np.where(binary > 0)
    if len(non_white_coords[0]) < 10:
        logger.info("No significant non-white region found in search area")
        return None

    min_ry = int(np.min(non_white_coords[0]))
    max_ry = int(np.max(non_white_coords[0]))
    min_rx = int(np.min(non_white_coords[1]))
    max_rx = int(np.max(non_white_coords[1]))

    rx, ry = min_rx, min_ry
    rw = max_rx - min_rx
    rh = max_ry - min_ry

    # Expand to ensure full coverage (add generous margin)
    expand = 15
    rx = max(0, rx - expand)
    ry = max(0, ry - expand)
    rw = min(roi.shape[1] - rx, rw + expand * 2)
    rh = min(roi.shape[0] - ry, rh + expand * 2)

    # Map back to full image coordinates
    img_x = search_x1 + rx
    img_y = search_y1 + ry
    img_w = rw
    img_h = rh

    # Require minimum size
    if rw * rh < w * h * 0.005:
        logger.info(f"Detected region too small ({rw*rh}px); skipping")
        return None

    logger.info(f"Detected sub-image at ({img_x}, {img_y}), size {img_w}x{img_h}")

    # Step C: Mask the sub-image area black
    cv2.rectangle(image, (img_x, img_y), (img_x + img_w, img_y + img_h), (0, 0, 0), -1)

    # Step D: Save highlight image (red outline on black mask)
    cv2.rectangle(image, (img_x, img_y), (img_x + img_w, img_y + img_h), (0, 0, 255), 3)
    highlight_path = os.path.join(output_dir, f"{base_name}_sub_image_mask.png")
    cv2.imwrite(highlight_path, image)
    # Restore red outline to black fill
    cv2.rectangle(image, (img_x, img_y), (img_x + img_w, img_y + img_h), (0, 0, 0), -1)
    logger.info(f"Saved sub-image mask highlight to: {highlight_path}")

    return {"x": img_x, "y": img_y, "w": img_w, "h": img_h}


def _map_translations_to_raw(
    raw_blocks: List[dict], merged_blocks: List[dict]
) -> List[dict]:
    """Map translations from merged blocks back to raw blocks.

    Each raw block keeps its exact original position/bbox, but gets
    the translated text from the corresponding merged block.

    Args:
        raw_blocks: Original unmerged text blocks with exact positions.
        merged_blocks: Merged blocks with translations.

    Returns:
        Raw blocks with translated_text added.
    """
    for raw in raw_blocks:
        raw_text = raw.get("text", "").strip().lower()
        for merged in merged_blocks:
            merged_text = merged.get("text", "").strip().lower()
            # Check if raw text is part of the merged text
            if raw_text and raw_text in merged_text:
                raw["translated_text"] = merged.get("translated_text", "")
                raw["category"] = merged.get("category", "general")
                break
        else:
            # No match found — translate individually
            raw["translated_text"] = raw.get("text", "")
            raw["category"] = raw.get("category", "general")

    return raw_blocks


def _save_section_highlight(
    image_path: str,
    text_blocks: List[dict],
    section_info: Optional[dict],
    output_dir: str,
) -> Optional[str]:
    """Save an image with the detected design pack section highlighted in red.

    Args:
        image_path: Path to the original image.
        text_blocks: All extracted text blocks.
        section_info: Section detection result.
        output_dir: Directory for output files.

    Returns:
        Path to the saved highlight image, or None.
    """
    if not section_info or not section_info.get("found"):
        logger.info("No design pack section found; skipping section highlight image")
        return None

    image = cv2.imread(image_path)
    if image is None:
        return None

    # Draw ALL text blocks in green (thin)
    for block in text_blocks:
        bbox = block.get("bbox", [])
        if len(bbox) < 4:
            continue
        pts = np.array(bbox, dtype=np.int32)
        cv2.polylines(image, [pts], True, (0, 255, 0), 1)

    # Draw section blocks in RED (thick) — overlays on top
    section_blocks = section_info.get("blocks", [])
    for block in section_blocks:
        bbox = block.get("bbox", [])
        if len(bbox) < 4:
            continue
        pts = np.array(bbox, dtype=np.int32)
        cv2.polylines(image, [pts], True, (0, 0, 255), 3)

    # Draw overall section bounding box in RED (thickest)
    section_bbox = section_info.get("bounding_box")
    if section_bbox and len(section_bbox) == 4:
        pts = np.array(section_bbox, dtype=np.int32)
        cv2.polylines(image, [pts], True, (0, 0, 255), 4)

    # Label the section
    method = section_info.get("method", "unknown")
    header = section_info.get("header_text", "")
    label = f"Design Pack Section [{method}]"
    if header:
        label += f": {header[:40]}"
    draw_text_cv2(image, label, (10, 30),
                  font_size=14, color=(0, 0, 255), bg_color=(255, 255, 255))

    base_name = Path(image_path).stem
    highlight_path = os.path.join(output_dir, f"{base_name}_section_highlight.png")
    cv2.imwrite(highlight_path, image)
    logger.info(f"Saved section highlight image to: {highlight_path}")

    return highlight_path


# ─── CLI Interface ───────────────────────────────────────────

@click.command()
@click.option(
    "--input", "-i", "input_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to the tech pack image.",
)
@click.option(
    "--output", "-o", "output_dir",
    default=None,
    type=click.Path(),
    help="Directory for output files (default: ./output).",
)
@click.option(
    "--format", "-f", "output_format",
    default="json",
    type=click.Choice(["json", "csv"]),
    help="Output format (default: json).",
)
@click.option(
    "--config", "-c", "config_path",
    default=None,
    type=click.Path(exists=True),
    help="Path to config YAML file.",
)
@click.option(
    "--no-annotate",
    is_flag=True,
    help="Skip generating annotated image.",
)
@click.option(
    "--log-file",
    default=None,
    type=click.Path(),
    help="Path to log file (default: auto-generated in output/logs/).",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Enable verbose (DEBUG) console output.",
)
def main(
    input_path,
    output_dir,
    output_format,
    config_path,
    no_annotate,
    log_file,
    verbose,
):
    """Tech Pack Translator - Extract and translate text from garment tech pack images."""
    # Initialize logging (console + file)
    log_path = setup_logging(log_file=log_file, verbose=verbose)

    # Load config
    config = load_config(config_path) if config_path else load_config()

    result = process_image(
        image_path=input_path,
        config=config,
        output_dir=output_dir,
        output_format=output_format,
        save_annotated=not no_annotate,
    )

    if result.get("error"):
        logger.error(f"Processing failed: {result['error']}")
        click.echo(f"Error: {result['error']}", err=True)
        sys.exit(1)
    else:
        output_path = output_dir or config.get('output', {}).get('output_dir', 'output')
        msg = f"Processing complete. Output saved to: {output_path}"
        logger.info(msg)
        click.echo(f"\n{msg}")
        click.echo(f"Log file: {log_path}")


if __name__ == "__main__":
    main()
