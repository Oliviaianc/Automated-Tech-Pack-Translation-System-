"""Image preprocessing module for Tech Pack Translator.

Handles image cleaning, deskew correction, contrast enhancement,
and standardization before OCR processing.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from .utils import logger


def load_image(image_path: str) -> np.ndarray:
    """Load an image from disk.

    Args:
        image_path: Path to the image file.

    Returns:
        Image as numpy array (BGR format for OpenCV).
    """
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    logger.info(f"Loaded image: {image_path} ({image.shape[1]}x{image.shape[0]})")
    return image


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert image to grayscale.

    Args:
        image: Input BGR image.

    Returns:
        Grayscale image.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """Apply denoising to the image.

    Uses Non-Local Means Denoising for colored images
    or Fast Non-Local Means for grayscale.

    Args:
        image: Input image (BGR or grayscale).
        strength: Denoising strength (higher = more denoising).

    Returns:
        Denoised image.
    """
    if len(image.shape) == 2:
        # Grayscale
        return cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
    else:
        # Color
        return cv2.fastNlMeansDenoisingColored(image, None, strength, 10, 7, 21)


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0,
                     tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Args:
        image: Input image (grayscale or BGR).
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for histogram equalization.

    Returns:
        Contrast-enhanced image.
    """
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    if len(image.shape) == 2:
        return clahe.apply(image)
    else:
        # Convert to LAB, apply CLAHE to L channel, convert back
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = clahe.apply(l)
        lab_eq = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def binarize(image: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Binarize (threshold) the image.

    Args:
        image: Input grayscale image.
        method: Thresholding method - 'otsu' or 'adaptive'.

    Returns:
        Binary image.
    """
    if method == "otsu":
        _, binary = cv2.threshold(
            image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    else:
        raise ValueError(f"Unknown binarization method: {method}")

    return binary


def deskew(image: np.ndarray) -> np.ndarray:
    """Auto-correct image skew/rotation.

    Uses the minimum area rectangle of all text-like contours
    to determine and correct the skew angle.
    Expands the canvas so no content is clipped during rotation.

    Args:
        image: Input grayscale image.

    Returns:
        Deskewed image.
    """
    # Binarize to find text regions
    binary = binarize(image, method="otsu")

    # Invert if needed (text should be white on black for contour finding)
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    # Find all contours
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Filter small contours (noise)
    min_area = image.shape[0] * image.shape[1] * 0.0001
    text_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if not text_contours:
        logger.warning("No text contours found for deskew; returning original")
        return image

    # Combine all text contours
    all_points = np.vstack(text_contours)

    # Get minimum area rectangle
    rect = cv2.minAreaRect(all_points)
    angle = rect[2]

    # Normalize angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Skip if angle is negligible
    if abs(angle) < 0.5:
        logger.info("Image is already straight (angle < 0.5°)")
        return image

    logger.info(f"Deskewing image by {angle:.2f}°")

    # Rotate image — compute new canvas size to avoid clipping
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Calculate new bounding box dimensions
    radians = np.radians(angle)
    cos_a = abs(np.cos(radians))
    sin_a = abs(np.sin(radians))
    new_w = int(w * cos_a + h * sin_a)
    new_h = int(h * cos_a + w * sin_a)

    # Adjust rotation matrix to center the result in the new canvas
    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(
        image, rotation_matrix, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return rotated


def resize_to_dpi(image: np.ndarray, current_dpi: int = 72,
                  target_dpi: int = 0) -> np.ndarray:
    """Resize image to target DPI for consistent OCR quality.

    Args:
        image: Input image.
        current_dpi: Assumed current DPI of the image.
        target_dpi: Desired DPI for OCR processing. If 0 or less,
            no resizing is performed.

    Returns:
        Resized image (or original if target_dpi <= 0).
    """
    if target_dpi <= 0 or current_dpi == target_dpi:
        return image

    scale = target_dpi / current_dpi
    h, w = image.shape[:2]
    new_size = (int(w * scale), int(h * scale))

    logger.info(f"Resizing from {current_dpi} DPI to {target_dpi} DPI "
                f"({w}x{h} -> {new_size[0]}x{new_size[1]})")

    return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)


def preprocess(image_path: str, config: dict = None) -> np.ndarray:
    """Full preprocessing pipeline for a tech pack image.

    Applies configurable preprocessing steps in sequence:
    1. Load image
    2. Resize to target DPI
    3. Denoise
    4. Convert to grayscale
    5. Deskew
    6. Enhance contrast

    Args:
        image_path: Path to the image file.
        config: Configuration dictionary. Uses defaults if None.

    Returns:
        Preprocessed image (grayscale, enhanced).
    """
    if config is None:
        config = {}

    preproc_config = config.get("preprocessing", {})

    # Step 1: Load
    image = load_image(image_path)

    # Step 2: Resize to target DPI (0 = skip)
    target_dpi = preproc_config.get("target_dpi", 0)
    image = resize_to_dpi(image, current_dpi=72, target_dpi=target_dpi)

    # Step 3: Denoise
    if preproc_config.get("denoise", True):
        image = denoise(image)
        logger.info("Applied denoising")

    # Step 4: Convert to grayscale
    if preproc_config.get("grayscale", True):
        image = convert_to_grayscale(image)
        logger.info("Converted to grayscale")

    # Step 5: Deskew
    if preproc_config.get("deskew", True):
        image = deskew(image)

    # Step 6: Enhance contrast
    if preproc_config.get("contrast_enhance", True):
        image = enhance_contrast(image)
        logger.info("Applied contrast enhancement")

    return image
