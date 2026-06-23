"""Tests for the OCR module."""

import pytest
import numpy as np
import cv2
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ocr import (
    extract_text,
    merge_text_blocks,
    get_full_text,
)


@pytest.fixture
def sample_text_image():
    """Create a synthetic image with clear text for OCR testing."""
    img = np.ones((300, 600, 3), dtype=np.uint8) * 255

    # Add multiple text lines
    cv2.putText(img, "DESIGN PACK", (200, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "Style: Casual Shirt", (50, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "Fabric: Cotton", (50, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "Color: Navy Blue", (50, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "Size: M/L/XL", (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return img


@pytest.fixture
def text_blocks():
    """Create mock text blocks for testing merge functions."""
    return [
        {
            "text": "DESIGN",
            "confidence": 0.95,
            "bbox": [[190, 30], [280, 30], [280, 55], [190, 55]],
            "center": (235.0, 42.5),
        },
        {
            "text": "PACK",
            "confidence": 0.93,
            "bbox": [[290, 30], [350, 30], [350, 55], [290, 55]],
            "center": (320.0, 42.5),
        },
        {
            "text": "Style: Casual Shirt",
            "confidence": 0.97,
            "bbox": [[40, 100], [220, 100], [220, 125], [40, 125]],
            "center": (130.0, 112.5),
        },
        {
            "text": "Fabric: Cotton",
            "confidence": 0.98,
            "bbox": [[40, 140], [180, 140], [180, 165], [40, 165]],
            "center": (110.0, 152.5),
        },
        {
            "text": "Color: Navy Blue",
            "confidence": 0.99,
            "bbox": [[40, 180], [200, 180], [200, 205], [40, 205]],
            "center": (120.0, 192.5),
        },
    ]


class TestMergeTextBlocks:
    def test_merge_same_line(self, text_blocks):
        """DESIGN and PACK should be merged into one line."""
        merged = merge_text_blocks(text_blocks, line_tolerance=20.0)
        # First two blocks should be merged
        texts = [b["text"] for b in merged]
        assert len(merged) < len(text_blocks)
        # Check that "DESIGN" and "PACK" are combined
        has_design_pack = any("DESIGN" in t and "PACK" in t for t in texts)
        assert has_design_pack

    def test_merge_different_lines(self, text_blocks):
        """Lines with different y should stay separate."""
        merged = merge_text_blocks(text_blocks, line_tolerance=5.0)
        # With tight tolerance, DESIGN and PACK on same y-level merge,
        # but other lines should stay separate
        assert len(merged) >= 3

    def test_merge_empty_list(self):
        result = merge_text_blocks([], line_tolerance=10.0)
        assert result == []


class TestGetFullText:
    def test_get_full_text(self, text_blocks):
        full_text = get_full_text(text_blocks)
        assert "DESIGN" in full_text
        assert "Style" in full_text or "Casual" in full_text
        assert "Fabric" in full_text or "Cotton" in full_text
        assert len(full_text) > 0

    def test_get_full_text_empty(self):
        result = get_full_text([])
        assert result == ""
