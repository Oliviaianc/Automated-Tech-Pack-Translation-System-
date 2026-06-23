"""Tests for the section locator module."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.section_locator import (
    find_design_pack_section,
    classify_text_types,
)


@pytest.fixture
def text_blocks_with_design_pack():
    """Mock text blocks including a design pack section."""
    return [
        # Header area
        {"text": "COMPANY NAME", "confidence": 0.95,
         "bbox": [[200, 10], [350, 10], [350, 30], [200, 30]],
         "center": (275.0, 20.0)},
        {"text": "TECH PACK", "confidence": 0.96,
         "bbox": [[220, 35], [330, 35], [330, 55], [220, 55]],
         "center": (275.0, 45.0)},

        # Design pack section
        {"text": "DESIGN PACK", "confidence": 0.97,
         "bbox": [[30, 80], [160, 80], [160, 105], [30, 105]],
         "center": (95.0, 92.5)},
        {"text": "Style: Casual Jacket", "confidence": 0.98,
         "bbox": [[30, 110], [220, 110], [220, 135], [30, 135]],
         "center": (125.0, 122.5)},
        {"text": "Fabric: Cotton Twill", "confidence": 0.99,
         "bbox": [[30, 140], [210, 140], [210, 165], [30, 165]],
         "center": (120.0, 152.5)},
        {"text": "Season: Spring 2025", "confidence": 0.98,
         "bbox": [[30, 170], [220, 170], [220, 195], [30, 195]],
         "center": (125.0, 182.5)},

        # Measurements area (below design pack)
        {"text": "MEASUREMENTS", "confidence": 0.97,
         "bbox": [[30, 220], [160, 220], [160, 245], [30, 245]],
         "center": (95.0, 232.5)},
        {"text": "Chest: 110 cm", "confidence": 0.99,
         "bbox": [[30, 255], [160, 255], [160, 275], [30, 275]],
         "center": (95.0, 265.0)},
        {"text": "Length: 72 cm", "confidence": 0.99,
         "bbox": [[30, 285], [160, 285], [160, 305], [30, 305]],
         "center": (95.0, 295.0)},
    ]


@pytest.fixture
def text_blocks_without_design_pack():
    """Mock text blocks without an obvious design pack header."""
    return [
        {"text": "GARMENT SPEC SHEET", "confidence": 0.95,
         "bbox": [[150, 10], [400, 10], [400, 35], [150, 35]],
         "center": (275.0, 22.5)},
        {"text": "Style: Basic Tee", "confidence": 0.98,
         "bbox": [[30, 60], [180, 60], [180, 80], [30, 80]],
         "center": (105.0, 70.0)},
        {"text": "Fabric: 100% Cotton", "confidence": 0.99,
         "bbox": [[30, 90], [210, 90], [210, 110], [30, 110]],
         "center": (120.0, 100.0)},
        {"text": "Color: White", "confidence": 0.97,
         "bbox": [[30, 120], [140, 120], [140, 140], [30, 140]],
         "center": (85.0, 130.0)},
    ]


class TestFindDesignPackSection:
    def test_find_by_keyword(self, text_blocks_with_design_pack):
        result = find_design_pack_section(text_blocks_with_design_pack)
        assert result is not None
        assert result["found"] is True
        assert result["method"] == "keyword"
        assert result["header_text"] == "DESIGN PACK"
        # Should include blocks in and around the design pack section
        assert len(result["blocks"]) >= 3

    def test_keyword_case_insensitive(self):
        blocks = [
            {"text": "Design Pack", "confidence": 0.95,
             "bbox": [[30, 80], [160, 80], [160, 105], [30, 105]],
             "center": (95.0, 92.5)},
            {"text": "Style: Shirt", "confidence": 0.98,
             "bbox": [[30, 110], [180, 110], [180, 135], [30, 135]],
             "center": (105.0, 122.5)},
        ]
        result = find_design_pack_section(blocks)
        assert result is not None
        assert result["found"] is True
        assert result["method"] == "keyword"

    def test_fallback_when_no_keyword(self, text_blocks_without_design_pack):
        result = find_design_pack_section(text_blocks_without_design_pack)
        # Should fall back to position-based detection
        assert result is not None
        assert result["found"] is True
        assert result["method"] == "fallback_position"

    def test_custom_keywords(self):
        blocks = [
            {"text": "PRODUCT DESCRIPTION", "confidence": 0.97,
             "bbox": [[30, 80], [250, 80], [250, 105], [30, 105]],
             "center": (140.0, 92.5)},
            {"text": "Item: Jacket", "confidence": 0.98,
             "bbox": [[30, 110], [150, 110], [150, 135], [30, 135]],
             "center": (90.0, 122.5)},
        ]
        result = find_design_pack_section(
            blocks,
            keywords=["product description"],
        )
        assert result is not None
        assert result["found"] is True
        assert result["method"] == "keyword"
        assert "PRODUCT DESCRIPTION" in result["header_text"]

    def test_empty_blocks(self):
        result = find_design_pack_section([])
        assert result is None

    def test_bounding_box_computed(self, text_blocks_with_design_pack):
        result = find_design_pack_section(text_blocks_with_design_pack)
        assert result is not None
        assert "bounding_box" in result
        bbox = result["bounding_box"]
        assert bbox is not None
        assert len(bbox) == 4  # Four corners
        # Each corner should have x,y coordinates
        for corner in bbox:
            assert len(corner) == 2


class TestClassifyTextTypes:
    def test_classify_measurement(self):
        blocks = [
            {"text": "Chest: 110 cm", "confidence": 0.99,
             "bbox": [[0, 0], [100, 0], [100, 20], [0, 20]],
             "center": (50.0, 10.0)},
        ]
        result = classify_text_types(blocks)
        assert result[0]["category"] == "measurement"

    def test_classify_garment_term(self):
        blocks = [
            {"text": "Collar and Cuff Details", "confidence": 0.95,
             "bbox": [[0, 0], [180, 0], [180, 20], [0, 20]],
             "center": (90.0, 10.0)},
        ]
        result = classify_text_types(blocks)
        assert result[0]["category"] == "garment_term"

    def test_classify_code(self):
        blocks = [
            {"text": "ST-2025-001", "confidence": 0.99,
             "bbox": [[0, 0], [120, 0], [120, 20], [0, 20]],
             "center": (60.0, 10.0)},
        ]
        result = classify_text_types(blocks)
        assert result[0]["category"] == "code"

    def test_classify_general(self):
        blocks = [
            {"text": "Note: Please review before production", "confidence": 0.92,
             "bbox": [[0, 0], [300, 0], [300, 20], [0, 20]],
             "center": (150.0, 10.0)},
        ]
        result = classify_text_types(blocks)
        assert result[0]["category"] == "general"
