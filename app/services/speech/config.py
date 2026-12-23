"""Configuration dataclasses and presets for the Seamless speech pipeline."""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from app.services.speech.exceptions import ConfigurationError

load_dotenv()


@dataclass(frozen=True)
class LanguageProfile:
    """Provider-specific settings for one language supported by voice calls."""
    code: str
    display_name: str
    speech_locale: str
    translator_code: str
    tts_locale: str
    tts_voice: str


SUPPORTED_LANGUAGES = {
    "en": LanguageProfile(
        code="en",
        display_name="English",
        speech_locale="en-US",
        translator_code="en",
        tts_locale="en-US",
        tts_voice="en-US-JennyNeural",
    ),
    "ru": LanguageProfile(
        code="ru",
        display_name="Russian",
        speech_locale="ru-RU",
        translator_code="ru",
        tts_locale="ru-RU",
        tts_voice="ru-RU-SvetlanaNeural",
    ),
    "cs": LanguageProfile(
        code="cs",
        display_name="Czech",
        speech_locale="cs-CZ",
        translator_code="cs",
        tts_locale="cs-CZ",
        tts_voice="cs-CZ-AntoninNeural",
    ),
    "de": LanguageProfile(
        code="de",
        display_name="German",
        speech_locale="de-DE",
        translator_code="de",
        tts_locale="de-DE",
        tts_voice="de-DE-KatjaNeural",
    ),
    "tr": LanguageProfile(
        code="tr",
        display_name="Turkish",
        speech_locale="tr-TR",
        translator_code="tr",
        tts_locale="tr-TR",
        tts_voice="tr-TR-EmelNeural",
    ),
}


def get_language_profile(language_code: str) -> LanguageProfile:
    """Returns provider settings for a supported language code."""
    normalized_code = language_code.strip().lower()
    try:
        return SUPPORTED_LANGUAGES[normalized_code]
    except KeyError:
        supported_codes = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ConfigurationError(
            f"Unsupported language '{language_code}'. "
            f"Supported language codes: {supported_codes}."
        ) from None


@dataclass(frozen=True)
class AzureCredentials:
    """Encapsulates Azure AI service credentials loaded from the environment."""
    speech_key: str
    speech_region: str
    translator_key: str
    translator_endpoint: str
    translator_region: Optional[str] = None

    @classmethod
    def from_env(cls) -> "AzureCredentials":
        speech_key = os.getenv("AZURE_SPEECH_KEY")
        speech_region = os.getenv("AZURE_SPEECH_REGION")
        translator_key = os.getenv("AZURE_TRANSLATOR_KEY")
        translator_endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")
        translator_region = os.getenv("AZURE_TRANSLATOR_REGION")

        if not speech_key or not speech_region:
            raise ConfigurationError(
                "Missing AZURE_SPEECH_KEY or AZURE_SPEECH_REGION in environment."
            )
        if not translator_key or not translator_endpoint:
            raise ConfigurationError(
                "Missing AZURE_TRANSLATOR_KEY or AZURE_TRANSLATOR_ENDPOINT in environment."
            )

        return cls(
            speech_key=speech_key,
            speech_region=speech_region,
            translator_key=translator_key,
            translator_endpoint=translator_endpoint.rstrip("/"),
            translator_region=translator_region,
        )


@dataclass(frozen=True)
class PipelineConfig:
    """Language, voice, and timing parameters for a speech translation direction."""
    source_language: str
    target_language: str
    tts_voice: str
    tts_language: str
    segmentation_silence_ms: str = "700"
    max_queue_size: int = 5
    translation_timeout_seconds: float = 8.0

    @classmethod
    def for_languages(
        cls, source_language: str, target_language: str
    ) -> "PipelineConfig":
        """Builds pipeline settings for a supported source/target language pair."""
        source = get_language_profile(source_language)
        target = get_language_profile(target_language)
        return cls(
            source_language=source.speech_locale,
            target_language=target.translator_code,
            tts_language=target.tts_locale,
            tts_voice=target.tts_voice,
            segmentation_silence_ms="700",
            max_queue_size=5,
            translation_timeout_seconds=8.0,
        )

    @classmethod
    def english_to_russian(cls) -> "PipelineConfig":
        """Preset for English speech input translated to Russian voice output."""
        return cls.for_languages("en", "ru")

    @classmethod
    def russian_to_english(cls) -> "PipelineConfig":
        """Preset for Russian speech input translated to English voice output."""
        return cls.for_languages("ru", "en")