import unittest

from app.services.speech.config import PipelineConfig, SUPPORTED_LANGUAGES


class TurkishLanguageConfigTests(unittest.TestCase):
    def test_turkish_profile_uses_provider_locales_and_voice(self) -> None:
        profile = SUPPORTED_LANGUAGES["tr"]

        self.assertEqual(profile.display_name, "Turkish")
        self.assertEqual(profile.speech_locale, "tr-TR")
        self.assertEqual(profile.translator_code, "tr")
        self.assertEqual(profile.tts_locale, "tr-TR")
        self.assertEqual(profile.tts_voice, "tr-TR-EmelNeural")

    def test_turkish_pairs_build_in_both_directions(self) -> None:
        for language_code in ("en", "ru", "cs", "de"):
            with self.subTest(language_code=language_code):
                to_turkish = PipelineConfig.for_languages(language_code, "tr")
                from_turkish = PipelineConfig.for_languages("tr", language_code)

                self.assertEqual(to_turkish.target_language, "tr")
                self.assertEqual(to_turkish.tts_language, "tr-TR")
                self.assertEqual(to_turkish.tts_voice, "tr-TR-EmelNeural")
                self.assertEqual(from_turkish.source_language, "tr-TR")
                self.assertEqual(
                    from_turkish.target_language,
                    SUPPORTED_LANGUAGES[language_code].translator_code,
                )
