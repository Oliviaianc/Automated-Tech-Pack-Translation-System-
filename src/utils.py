"""Shared utility functions for the Tech Pack Translator."""

import os
import cv2
import yaml
import logging
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime

# Root logger for the package — handlers are added by setup_logging()
logger = logging.getLogger("techpack_translator")
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.NullHandler())  # Default: silent until setup_logging() is called


def setup_logging(log_file: Optional[str] = None, verbose: bool = False) -> str:
    """Configure logging with console and optional file output.

    Must be called once at application startup before any logging occurs.
    Subsequent calls are harmless (handlers are only added once).

    Args:
        log_file: Path to the log file. If None, a timestamped file is
            created in the project's ``output/`` directory.
        verbose: If True, set console level to DEBUG (otherwise INFO).

    Returns:
        The absolute path to the log file being written.
    """
    # Guard against double-initialization
    if getattr(setup_logging, "_initialized", False):
        return getattr(setup_logging, "_log_path", "")

    # Resolve log file path
    if log_file is None:
        project_root = Path(__file__).parent.parent
        log_dir = project_root / "output" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = str(log_dir / f"techpack_translator_{timestamp}.log")

    log_path = str(Path(log_file).resolve())

    # Formatter shared by all handlers
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Console handler ---
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # --- File handler (always DEBUG so the log file captures everything) ---
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Also capture logs from sub-modules
    for child in [
        "techpack_translator.preprocessing",
        "techpack_translator.ocr",
        "techpack_translator.section_locator",
        "techpack_translator.translator",
        "techpack_translator.postprocessing",
    ]:
        child_logger = logging.getLogger(child)
        child_logger.handlers.clear()
        child_logger.propagate = True  # bubble up to root logger

    setup_logging._initialized = True
    setup_logging._log_path = log_path

    # First log messages
    logger.info("=" * 60)
    logger.info("Tech Pack Translator — session start")
    logger.info(f"Log file: {log_path}")
    logger.info("=" * 60)

    return log_path


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to settings.yaml. Defaults to config/settings.yaml
            relative to the project root.

    Returns:
        Dictionary with configuration values.
    """
    if config_path is None:
        # Find config relative to this file's location
        project_root = Path(__file__).parent.parent
        config_path = project_root / "config" / "settings.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def load_glossary(glossary_path: str = None) -> Dict[str, str]:
    """Load translation glossary from JSON file.

    Args:
        glossary_path: Path to glossary.json. Defaults to config/glossary.json
            relative to the project root.

    Returns:
        Dictionary mapping English terms to Chinese translations.
    """
    import json

    if glossary_path is None:
        project_root = Path(__file__).parent.parent
        glossary_path = project_root / "config" / "glossary.json"

    with open(glossary_path, "r", encoding="utf-8") as f:
        glossary = json.load(f)

    # Sort by key length (longest first) for greedy matching
    sorted_glossary = dict(
        sorted(glossary.items(), key=lambda x: len(x[0]), reverse=True)
    )

    logger.info(f"Loaded {len(sorted_glossary)} glossary terms")
    return sorted_glossary


def get_project_root() -> Path:
    """Get the project root directory.

    Returns:
        Path object pointing to the project root.
    """
    return Path(__file__).parent.parent


def ensure_dir(dir_path: str) -> Path:
    """Ensure a directory exists, creating it if necessary.

    Args:
        dir_path: Path to the directory.

    Returns:
        Path object for the directory.
    """
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ─── Chinese-capable font for image text rendering ─────────────

# Cache for the Pillow font object
_chinese_font = None
_chinese_font_path = None


def _find_chinese_font() -> str:
    """Find a Chinese-capable TrueType font on the system.

    Returns:
        Path to a usable font file.
    """
    import platform

    candidates = []

    if platform.system() == "Darwin":
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ]
    elif platform.system() == "Linux":
        candidates = [
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttf",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
        ]
    elif platform.system() == "Windows":
        candidates = [
            "C:\\Windows\\Fonts\\msyh.ttc",
            "C:\\Windows\\Fonts\\simsun.ttc",
            "C:\\Windows\\Fonts\\arialuni.ttf",
        ]

    # Also check common locations
    candidates.extend([
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ])

    for path in candidates:
        if os.path.exists(path):
            return path

    # Last resort: try to find any .ttf/.ttc with CJK support
    import glob
    for pattern in ["/usr/share/fonts/**/*.ttf", "/usr/share/fonts/**/*.ttc",
                     "/System/Library/Fonts/**/*.ttf", "/System/Library/Fonts/**/*.ttc"]:
        for f in glob.glob(pattern, recursive=True):
            return f

    return None


def get_chinese_font(size: int = 16):
    """Get a Pillow ImageFont that supports Chinese characters.

    Args:
        size: Font size in pixels.

    Returns:
        PIL.ImageFont object, or None if no Chinese font is available.
    """
    global _chinese_font, _chinese_font_path
    from PIL import ImageFont

    font_path = _find_chinese_font()

    if font_path is None:
        return ImageFont.load_default()

    if font_path == _chinese_font_path and _chinese_font is not None:
        return _chinese_font.font_variant(size=size)

    try:
        _chinese_font = ImageFont.truetype(font_path, size)
        _chinese_font_path = font_path
        logger.info(f"Using font: {font_path}")
        return _chinese_font
    except Exception as e:
        logger.warning(f"Failed to load font {font_path}: {e}")
        return ImageFont.load_default()


def draw_text_cv2(
    image: "np.ndarray",
    text: str,
    position: tuple,
    font_size: int = 14,
    color: tuple = (0, 0, 255),
    bg_color: tuple = None,
) -> "np.ndarray":
    """Draw text on an OpenCV image with Chinese/Unicode support via Pillow.

    Args:
        image: OpenCV BGR image (modified in place).
        text: Text to draw (supports Chinese, English, mixed).
        position: (x, y) top-left position.
        font_size: Font size.
        color: BGR text color.
        bg_color: BGR background color (drawn behind text).
            Pass None to skip background rectangle.

    Returns:
        The modified image.
    """
    from PIL import Image, ImageDraw

    font = get_chinese_font(font_size)
    if font is None:
        return image

    # Convert OpenCV BGR → Pillow RGB
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # Pillow colors are RGB
    pil_color = (color[2], color[1], color[0])

    # Get text bounding box
    bbox = draw.textbbox(position, text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Draw background rectangle (if requested)
    if bg_color is not None:
        pil_bg = (bg_color[2], bg_color[1], bg_color[0])
        draw.rectangle(
            [position[0] - 2, position[1] - 2,
             position[0] + tw + 2, position[1] + th + 2],
            fill=pil_bg,
        )

    # Draw text
    draw.text(position, text, font=font, fill=pil_color)

    # Convert back to OpenCV BGR
    image[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    return image
