"""Tests for the preprocessing module."""

import pytest
import numpy as np
import cv2
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import (
    load_image,
    convert_to_grayscale,
    denoise,
    enhance_contrast,
    binarize,
    deskew,
    resize_to_dpi,
    preprocess,
)


@pytest.fixture
def sample_image():
    """Create a synthetic image for testing."""
    img = np.ones((200, 400, 3), dtype=np.uint8) * 255
    # Add some text-like content
    cv2.putText(img, "Test Design Pack", (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    # Add some noise
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


@pytest.fixture
def sample_image_path(tmp_path, sample_image):
    """Save sample image to a temp file."""
    path = tmp_path / "test_techpack.png"
    cv2.imwrite(str(path), sample_image)
    return str(path)


class TestLoadImage:
    def test_load_valid_image(self, sample_image_path):
        img = load_image(sample_image_path)
        assert img is not None
        assert img.shape[0] == 200
        assert img.shape[1] == 400

    def test_load_nonexistent_image(self):
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/image.png")


class TestGrayscaleConversion:
    def test_convert_to_grayscale(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        assert len(gray.shape) == 2
        assert gray.shape == (200, 400)


class TestDenoise:
    def test_denoise_grayscale(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        denoised = denoise(gray, strength=5)
        assert denoised.shape == gray.shape
        assert denoised.dtype == np.uint8

    def test_denoise_color(self, sample_image):
        denoised = denoise(sample_image, strength=5)
        assert denoised.shape == sample_image.shape


class TestContrastEnhancement:
    def test_enhance_contrast_grayscale(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        enhanced = enhance_contrast(gray)
        assert enhanced.shape == gray.shape

    def test_enhance_contrast_color(self, sample_image):
        enhanced = enhance_contrast(sample_image)
        assert enhanced.shape == sample_image.shape


class TestBinarize:
    def test_binarize_otsu(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        binary = binarize(gray, method="otsu")
        assert binary.shape == gray.shape
        # Should be binary (only 0 and 255)
        unique = np.unique(binary)
        assert all(v in [0, 255] for v in unique)

    def test_binarize_adaptive(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        binary = binarize(gray, method="adaptive")
        assert binary.shape == gray.shape

    def test_binarize_invalid_method(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        with pytest.raises(ValueError):
            binarize(gray, method="invalid")


class TestDeskew:
    def test_deskew_straight_image(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        result = deskew(gray)
        assert result.shape == gray.shape

    def test_deskew_rotated_image(self, sample_image):
        gray = convert_to_grayscale(sample_image)
        # Rotate by 5 degrees
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w/2, h/2), 5, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h))
        result = deskew(rotated)
        assert result.shape == rotated.shape


class TestResizeToDPI:
    def test_resize_same_dpi(self, sample_image):
        result = resize_to_dpi(sample_image, current_dpi=300, target_dpi=300)
        assert result.shape == sample_image.shape

    def test_resize_upscale(self, sample_image):
        result = resize_to_dpi(sample_image, current_dpi=72, target_dpi=144)
        assert result.shape[0] > sample_image.shape[0]
        assert result.shape[1] > sample_image.shape[1]


class TestPreprocessPipeline:
    def test_preprocess_end_to_end(self, sample_image_path, tmp_path):
        config = {
            "preprocessing": {
                "target_dpi": 72,
                "deskew": True,
                "contrast_enhance": True,
                "denoise": True,
                "grayscale": True,
            }
        }
        result = preprocess(sample_image_path, config)
        assert len(result.shape) == 2  # Should be grayscale
        assert result is not None
