"""
Bidirectional Call Session Coordinator for Seamless.
Manages concurrent speech translation tracks for two participants.
"""

import logging
import threading
from typing import Callable, Dict, Optional

from app.services.speech.config import (
    AzureCredentials,
    PipelineConfig,
    get_language_profile,
)
from app.services.speech.exceptions import ConfigurationError, SpeechPipelineError
from app.services.speech.pipeline import SpeechPipeline

logger = logging.getLogger("seamless.speech.session")


class CallSession:
    """
    Coordinates real-time two-way translation between two participants.
    """

    def __init__(
        self,
        session_id: str,
        pin: Optional[str] = None,
        credentials: Optional[AzureCredentials] = None,
        on_transcript_event: Optional[Callable[[str, str, str, bool], None]] = None,
        on_translation_event: Optional[Callable[[str, str, str, float], None]] = None,
        on_audio_output_event: Optional[Callable[[str, bytes], None]] = None,
        on_metrics_event: Optional[Callable[[str, str, dict], None]] = None,
        on_ser_event: Optional[Callable[[str, str, dict], None]] = None,
        on_session_error: Optional[Callable[[str, str, Exception], None]] = None,
        language_a: str = "en",
        language_b: str = "ru",
    ) -> None:
        self.session_id = session_id
        self.pin: Optional[str] = pin.strip() if pin else None
        self.credentials = credentials or AzureCredentials.from_env()
        self.language_a = get_language_profile(language_a)
        self.language_b = get_language_profile(language_b)

        if self.language_a.code == self.language_b.code:
            raise ConfigurationError(
                "A call requires two different participant languages."
            )

        # Pluggable event consumers for UI and WebSocket streamers
        self._on_transcript = on_transcript_event
        self._on_translation = on_translation_event
        self._on_audio_output = on_audio_output_event
        self._on_metrics = on_metrics_event
        self._on_ser = on_ser_event
        self._on_error = on_session_error

        self._lock = threading.Lock()
        self._is_active = False

        # Initialize configurations
        self._config_a_to_b = PipelineConfig.for_languages(
            self.language_a.code, self.language_b.code
        )
        self._config_b_to_a = PipelineConfig.for_languages(
            self.language_b.code, self.language_a.code
        )

        # Speech pipeline instances
        self._pipeline_a_to_b: Optional[SpeechPipeline] = None
        self._pipeline_b_to_a: Optional[SpeechPipeline] = None

        self._initialize_pipelines()

    def verify_pin(self, candidate_pin: Optional[str]) -> bool:
        """
        Validates access against the session PIN.
        - If no PIN is configured on the session, access is open (True).
        - If a PIN is configured, candidate_pin must match exactly.
        """
        if not self.pin:
            return True
        if not candidate_pin:
            return False
        return candidate_pin.strip() == self.pin

    def _initialize_pipelines(self) -> None:
        """Constructs both streaming pipelines with wired event routing."""
        language_a = self.language_a.code
        language_b = self.language_b.code

        self._pipeline_a_to_b = SpeechPipeline(
            config=self._config_a_to_b,
            credentials=self.credentials,
            audio_source="stream",
            on_partial=lambda text: self._handle_transcript(language_a, language_b, text, False),
            on_final=lambda text, ts: self._handle_transcript(language_a, language_b, text, True),
            on_translation=lambda src, trans, lat: self._handle_translation(language_a, language_b, trans, lat),
            on_audio_chunk=lambda audio_bytes: self._handle_audio_output(language_b, audio_bytes),
            on_metrics=lambda metrics: self._handle_metrics(language_a, language_b, metrics),
            on_ser=lambda ser_data: self._handle_ser(language_a, language_b, ser_data),
            on_error=lambda stage, exc: self._handle_error(f"Track_{language_a}_to_{language_b}", stage, exc),
        )

        self._pipeline_b_to_a = SpeechPipeline(
            config=self._config_b_to_a,
            credentials=self.credentials,
            audio_source="stream",
            on_partial=lambda text: self._handle_transcript(language_b, language_a, text, False),
            on_final=lambda text, ts: self._handle_transcript(language_b, language_a, text, True),
            on_translation=lambda src, trans, lat: self._handle_translation(language_b, language_a, trans, lat),
            on_audio_chunk=lambda audio_bytes: self._handle_audio_output(language_a, audio_bytes),
            on_metrics=lambda metrics: self._handle_metrics(language_b, language_a, metrics),
            on_ser=lambda ser_data: self._handle_ser(language_b, language_a, ser_data),
            on_error=lambda stage, exc: self._handle_error(f"Track_{language_b}_to_{language_a}", stage, exc),
        )

    # -------------------------------------------------------------------------
    # Inbound Audio Stream Ingestion
    # -------------------------------------------------------------------------

    def push_audio(self, speaker_lang: str, audio_chunk: bytes) -> None:
        """
        Routes incoming PCM audio frames to the matching participant pipeline.

        Args:
            speaker_lang: A supported language code or locale for the speaker.
            audio_chunk: Raw 16kHz 16-bit mono PCM bytes.
        """
        if not self._is_active:
            return

        lang_prefix = speaker_lang.strip().lower().split("-")[0]
        if lang_prefix == self.language_a.code:
            if self._pipeline_a_to_b:
                self._pipeline_a_to_b.write_audio_chunk(audio_chunk)
        elif lang_prefix == self.language_b.code:
            if self._pipeline_b_to_a:
                self._pipeline_b_to_a.write_audio_chunk(audio_chunk)
        else:
            logger.warning(
                "Session [%s] received audio for unsupported speaker language: %s",
                self.session_id,
                speaker_lang,
            )

    # -------------------------------------------------------------------------
    # Internal Event Dispatchers
    # -------------------------------------------------------------------------

    def _handle_transcript(self, speaker: str, target: str, text: str, is_final: bool) -> None:
        if self._on_transcript:
            try:
                self._on_transcript(speaker, target, text, is_final)
            except Exception as exc:
                logger.error("Error in on_transcript callback: %s", exc)

    def _handle_translation(self, speaker: str, target: str, translated_text: str, latency: float) -> None:
        if self._on_translation:
            try:
                self._on_translation(speaker, target, translated_text, latency)
            except Exception as exc:
                logger.error("Error in on_translation callback: %s", exc)

    def _handle_audio_output(self, recipient_lang: str, audio_bytes: bytes) -> None:
        """Delivers synthesized speech to the recipient participant's audio sink."""
        if self._on_audio_output:
            try:
                self._on_audio_output(recipient_lang, audio_bytes)
            except Exception as exc:
                logger.error("Error in on_audio_output callback: %s", exc)

    def _handle_metrics(self, speaker: str, target: str, metrics: dict) -> None:
        """Forwards per-utterance latency telemetry to the session observer."""
        if self._on_metrics:
            try:
                self._on_metrics(speaker, target, metrics)
            except Exception as exc:
                logger.error("Error in on_metrics callback: %s", exc)

    def _handle_ser(self, speaker: str, target: str, ser_data: dict) -> None:
        """Forwards per-utterance Speech Emotion Recognition telemetry."""
        if self._on_ser:
            try:
                self._on_ser(speaker, target, ser_data)
            except Exception as exc:
                logger.error("Error in on_ser callback: %s", exc)

    def _handle_error(self, track_id: str, stage: str, exc: Exception) -> None:
        logger.error("Session [%s] error on %s in stage %s: %s", self.session_id, track_id, stage, exc)
        if self._on_error:
            try:
                self._on_error(track_id, stage, exc)
            except Exception as dispatch_exc:
                logger.error("Error in on_session_error callback: %s", dispatch_exc)

    # -------------------------------------------------------------------------
    # Lifecycle Management
    # -------------------------------------------------------------------------

    def start(self) -> None:
        """Starts both continuous speech recognition and synthesis tracks."""
        with self._lock:
            if self._is_active:
                return

            logger.info("Starting CallSession [%s]...", self.session_id)
            self._pipeline_a_to_b.start()
            self._pipeline_b_to_a.start()
            self._is_active = True
            logger.info("CallSession [%s] active with 2 concurrent tracks.", self.session_id)

    def stop(self, drain_timeout: float = 5.0) -> None:
        """Flushes in-flight audio and shuts down both underlying pipelines."""
        with self._lock:
            if not self._is_active:
                return

            logger.info("Stopping CallSession [%s]...", self.session_id)
            self._is_active = False

            if self._pipeline_a_to_b:
                self._pipeline_a_to_b.stop(drain_timeout=drain_timeout)
            if self._pipeline_b_to_a:
                self._pipeline_b_to_a.stop(drain_timeout=drain_timeout)

            logger.info("CallSession [%s] stopped cleanly.", self.session_id)

    @property
    def is_active(self) -> bool:
        return self._is_active