"""Tests for the translator module."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.translator import TechPackTranslator, create_translator


@pytest.fixture
def glossary():
    """Sample glossary for testing."""
    return {
        "seam allowance": "缝份",
        "collar": "领子",
        "fabric": "面料",
        "button": "钮扣",
        "design pack": "设计包",
    }


@pytest.fixture
def translator(glossary):
    """Create a translator with mock glossary (no API)."""
    return TechPackTranslator(
        provider="custom",  # custom = no API call, glossary only
        glossary=glossary,
    )


class TestGlossaryApplication:
    def test_exact_term_match(self, translator):
        result = translator.translate("seam allowance")
        assert "缝份" in result

    def test_case_insensitive_match(self, translator):
        result = translator.translate("Seam Allowance")
        assert "缝份" in result

    def test_term_within_sentence(self, translator):
        result = translator.translate("The collar and fabric are premium quality")
        assert "领子" in result
        assert "面料" in result

    def test_multiple_terms(self, translator):
        result = translator.translate(
            "Check seam allowance and button placement on collar"
        )
        assert "缝份" in result
        assert "钮扣" in result
        assert "领子" in result

    def test_longest_match_first(self, translator):
        """Longer terms should be matched before shorter ones."""
        # "seam allowance" should match before just "seam"
        result = translator.translate("seam allowance measurement")
        assert "缝份" in result


class TestTokenProtection:
    def test_protect_measurements(self, translator):
        result = translator.translate("Length: 15.5 cm")
        # Measurement should be preserved
        assert "15.5 cm" in result

    def test_protect_numbers(self, translator):
        result = translator.translate("Size: 42")
        assert "42" in result

    def test_protect_measurement_inches(self, translator):
        result = translator.translate("Width: 2.5 inches")
        assert "2.5 inches" in result


class TestBatchTranslation:
    def test_translate_batch(self, translator):
        texts = ["collar", "fabric type", "button size"]
        results = translator.translate_batch(texts)
        assert len(results) == 3
        assert "领子" in results[0]
        assert "面料" in results[1]
        assert "钮扣" in results[2]

    def test_translate_blocks(self, translator):
        blocks = [
            {"text": "collar", "confidence": 0.95},
            {"text": "fabric: cotton", "confidence": 0.98},
        ]
        result = translator.translate_blocks(blocks)
        assert len(result) == 2
        assert "translated_text" in result[0]
        assert "领子" in result[0]["translated_text"]


class TestEmptyInput:
    def test_empty_string(self, translator):
        result = translator.translate("")
        assert result == ""

    def test_whitespace_only(self, translator):
        result = translator.translate("   ")
        assert result == "   "

    def test_empty_batch(self, translator):
        result = translator.translate_batch([])
        assert result == []


class TestCreateTranslator:
    def test_factory_with_config(self):
        config = {
            "translation": {
                "provider": "custom",
                "source_lang": "en",
                "target_lang": "zh-CN",
            }
        }
        t = create_translator(config)
        assert t.provider == "custom"
        assert t.source_lang == "en"
        assert t.target_lang == "zh-CN"
