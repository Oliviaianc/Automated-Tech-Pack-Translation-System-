"""Translation module for converting tech pack text from English to Chinese.

Supports multiple translation backends:
- Google Translate (free, via deep-translator)
- DeepL API
- Custom glossary for domain-specific garment terminology
"""

import re
import os
from typing import Dict, List, Optional
from .utils import logger, load_glossary


class TechPackTranslator:
    """Translator specialized for garment/tech pack text.

    Handles:
    - Domain-specific glossary application
    - Protection of measurements, codes, and numbers from translation
    - Multiple translation backend support
    """

    def __init__(
        self,
        provider: str = "google",
        source_lang: str = "en",
        target_lang: str = "zh-CN",
        glossary: Dict[str, str] = None,
        protect_patterns: List[str] = None,
        config: dict = None,
    ):
        """Initialize the translator.

        Args:
            provider: Translation backend ("google", "deepl", "azure", "custom").
            source_lang: Source language code.
            target_lang: Target language code.
            glossary: Dictionary of source_term -> target_translation.
            protect_patterns: Regex patterns for text to protect from translation.
            config: Full configuration dictionary.
        """
        self.provider = provider
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.config = config or {}

        # Load glossary
        if glossary is None:
            try:
                self.glossary = load_glossary()
            except Exception:
                logger.warning("Could not load glossary; using empty glossary")
                self.glossary = {}
        else:
            # Sort by key length (longest first) for greedy matching
            self.glossary = dict(
                sorted(glossary.items(), key=lambda x: len(x[0]), reverse=True)
            )

        # Patterns to protect from translation
        if protect_patterns is None:
            translation_config = self.config.get("translation", {})
            protect_patterns = translation_config.get("protect_patterns", [])

        self.protect_patterns = [
            re.compile(p) for p in protect_patterns
        ]
        # Always protect pure numbers and common measurement patterns
        self.protect_patterns.append(re.compile(r'^\d+\.?\d*$'))
        self.protect_patterns.append(
            re.compile(r'\d+\.?\d*\s*(cm|mm|in|inch|inches|m)', re.IGNORECASE)
        )

        # Placeholder for protected text
        self._protected = {}
        self._placeholder_counter = 0

    def translate(self, text: str) -> str:
        """Translate a single text string to Chinese.

        Applies glossary first, then uses the translation API
        for remaining untranslated text.

        Args:
            text: English text to translate.

        Returns:
            Chinese translated text.
        """
        if not text or not text.strip():
            return text

        # Step 1: Apply glossary (exact matches)
        text = self._apply_glossary(text)

        # Step 2: Protect measurements, codes, numbers
        text = self._protect_tokens(text)

        # Step 3: Translate via API
        text = self._translate_via_api(text)

        # Step 4: Restore protected tokens
        text = self._restore_tokens(text)

        return text

    def translate_batch(self, texts: List[str]) -> List[str]:
        """Translate multiple text strings.

        Args:
            texts: List of English text strings.

        Returns:
            List of Chinese translated strings.
        """
        return [self.translate(t) for t in texts]

    def translate_blocks(
        self, blocks: List[Dict]
    ) -> List[Dict]:
        """Translate text blocks, preserving structure.

        Args:
            blocks: List of text block dictionaries from OCR.

        Returns:
            Same list with 'translated_text' field added.
        """
        for block in blocks:
            original = block.get("text", "")
            block["translated_text"] = self.translate(original)
        return blocks

    def _apply_glossary(self, text: str) -> str:
        """Apply glossary substitutions using greedy longest-match.

        Replaces known English garment terms with their Chinese
        equivalents before sending to the translation API.

        Args:
            text: Original text.

        Returns:
            Text with glossary terms replaced.
        """
        result = text
        for en_term, zh_term in self.glossary.items():
            # Case-insensitive replacement with word boundaries
            pattern = re.compile(
                re.escape(en_term),
                re.IGNORECASE,
            )
            if pattern.search(result):
                result = pattern.sub(f"__GLOSSARY__{zh_term}__ENDGLOSS__", result)

        # Clean up glossary markers
        result = result.replace("__GLOSSARY__", "").replace("__ENDGLOSS__", "")

        return result

    def _protect_tokens(self, text: str) -> str:
        """Replace protected tokens (measurements, codes) with placeholders.

        This prevents the translation API from modifying
        numbers, units, and codes.

        Args:
            text: Text to process.

        Returns:
            Text with protected tokens replaced by placeholders.
        """
        self._protected = {}
        self._placeholder_counter = 0
        result = text

        for pattern in self.protect_patterns:
            def _replace(match):
                placeholder = f"__PROTECTED_{self._placeholder_counter}__"
                self._protected[placeholder] = match.group(0)
                self._placeholder_counter += 1
                return placeholder

            result = pattern.sub(_replace, result)

        return result

    def _restore_tokens(self, text: str) -> str:
        """Restore protected tokens from placeholders.

        Args:
            text: Text with placeholders.

        Returns:
            Text with original protected tokens restored.
        """
        result = text
        for placeholder, original in self._protected.items():
            result = result.replace(placeholder, original)
        return result

    def _translate_via_api(self, text: str) -> str:
        """Call the translation API.

        Args:
            text: Text to translate.

        Returns:
            Translated text.
        """
        # Skip if text is mostly protected placeholders
        if self._is_mostly_protected(text):
            return text

        if self.provider == "google":
            return self._translate_google(text)
        elif self.provider == "deepl":
            return self._translate_deepl(text)
        elif self.provider == "custom":
            return self._translate_custom(text)
        else:
            logger.warning(f"Unknown provider '{self.provider}', returning original")
            return text

    def _translate_google(self, text: str) -> str:
        """Translate using Google Translate via deep-translator.

        Args:
            text: Text to translate.

        Returns:
            Translated text.
        """
        try:
            from deep_translator import GoogleTranslator
            translator = GoogleTranslator(
                source=self.source_lang,
                target=self.target_lang,
            )
            result = translator.translate(text)
            return result
        except Exception as e:
            logger.warning(f"Google Translate failed: {e}. "
                           "Trying googletrans fallback...")
            return self._translate_googletrans(text)

    def _translate_googletrans(self, text: str) -> str:
        """Fallback translation using googletrans library.

        Args:
            text: Text to translate.

        Returns:
            Translated text.
        """
        try:
            from googletrans import Translator
            translator = Translator()
            result = translator.translate(
                text, src=self.source_lang, dest=self.target_lang
            )
            return result.text
        except Exception as e:
            logger.error(f"All translation backends failed: {e}")
            return text  # Return original as last resort

    def _translate_deepl(self, text: str) -> str:
        """Translate using DeepL API.

        Requires DEEPL_API_KEY environment variable.

        Args:
            text: Text to translate.

        Returns:
            Translated text.
        """
        import os
        api_key = os.environ.get("DEEPL_API_KEY")

        if not api_key:
            logger.warning("DEEPL_API_KEY not set; falling back to Google")
            return self._translate_google(text)

        try:
            import urllib.request
            import urllib.parse
            import json as json_mod

            # Map language codes for DeepL
            # DeepL uses 'ZH' for Chinese
            target = "ZH" if "zh" in self.target_lang.lower() else self.target_lang.upper()

            post_data = urllib.parse.urlencode({
                "auth_key": api_key,
                "text": text,
                "source_lang": self.source_lang.upper(),
                "target_lang": target,
            }).encode("utf-8")

            req = urllib.request.Request(
                "https://api-free.deepl.com/v2/translate",
                data=post_data,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json_mod.loads(response.read().decode("utf-8"))
            return data["translations"][0]["text"]
        except Exception as e:
            logger.warning(f"DeepL translation failed: {e}")
            return text

    def _translate_custom(self, text: str) -> str:
        """Placeholder for a custom translation model.

        Override this method or provide a model via config
        to use a custom NMT model.

        Args:
            text: Text to translate.

        Returns:
            Translated text.
        """
        # Placeholder — users can extend this
        logger.info("Custom translation model not configured; "
                     "returning glossary-only translation")
        return text

    def _is_mostly_protected(self, text: str) -> bool:
        """Check if text consists mostly of protected placeholders.

        Args:
            text: Text to check.

        Returns:
            True if the text is mostly placeholders.
        """
        # Count non-placeholder characters
        text_without_placeholders = re.sub(
            r'__PROTECTED_\d+__', '', text
        ).strip()
        return len(text_without_placeholders) < 3


def create_translator(config: dict = None) -> TechPackTranslator:
    """Factory function to create a configured translator.

    Args:
        config: Configuration dictionary.

    Returns:
        Configured TechPackTranslator instance.
    """
    if config is None:
        config = {}

    translation_config = config.get("translation", {})

    return TechPackTranslator(
        provider=translation_config.get("provider", "google"),
        source_lang=translation_config.get("source_lang", "en"),
        target_lang=translation_config.get("target_lang", "zh-CN"),
        config=config,
    )
