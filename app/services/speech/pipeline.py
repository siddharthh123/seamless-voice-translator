"""
Unified, non-blocking speech recognition, translation, and synthesis pipeline.
Supports both local physical hardware (mic/speaker) and in-memory streaming I/O.
"""

import logging
import queue
import threading
import time
from typing import Callable, Optional

import azure.cognitiveservices.speech as speechsdk

from app.services.speech.config import AzureCredentials, PipelineConfig
from app.services.speech.emotion import AcousticProsodySER
from app.services.speech.exceptions import (
    ConfigurationError,
    RecognitionError,
    SynthesisError,
    TranslationError,
)
from app.services.speech.translator import AzureTranslatorClient

logger = logging.getLogger("seamless.speech.pipeline")

# 16 kHz, 16-bit mono = 32,000 bytes/sec
PREROLL_PCM_BYTES = 32000 * 1       # 1 second idle pre-roll
MAX_UTTERANCE_PCM_BYTES = 32000 * 15  # 15 seconds max active utterance buffer


class SpeechPipeline:
    """
    Bidirectional, real-time speech pipeline coordinating Azure STT,
    Azure Translator, Speech Emotion Recognition (SER), and an asynchronous TTS worker.
    """

    def __init__(
        self,
        config: PipelineConfig,
        credentials: Optional[AzureCredentials] = None,
        audio_source: str = "microphone",  # "microphone" or "stream"
        on_partial: Optional[Callable[[str], None]] = None,
        on_final: Optional[Callable[[str, float], None]] = None,
        on_translation: Optional[Callable[[str, str, float], None]] = None,
        on_synthesis_completed: Optional[Callable[[str, float, float], None]] = None,
        on_audio_chunk: Optional[Callable[[bytes], None]] = None,
        on_metrics: Optional[Callable[[dict], None]] = None,
        on_ser: Optional[Callable[[dict], None]] = None,
        on_error: Optional[Callable[[str, Exception], None]] = None,
    ) -> None:
        self.config = config
        self.credentials = credentials or AzureCredentials.from_env()
        self.audio_source = audio_source.lower()

        if self.audio_source not in ("microphone", "stream"):
            raise ConfigurationError(
                f"Unsupported audio_source '{audio_source}'. Must be 'microphone' or 'stream'."
            )

        # Pluggable event consumers
        self._on_partial = on_partial
        self._on_final = on_final
        self._on_translation = on_translation
        self._on_synthesis_completed = on_synthesis_completed
        self._on_audio_chunk = on_audio_chunk
        self._on_metrics = on_metrics
        self._on_ser = on_ser
        self._on_error = on_error

        # Translation & Acoustic SER clients
        self._translator = AzureTranslatorClient(self.credentials)
        self._ser = AcousticProsodySER(sample_rate=16000)

        # Thread-safe bounded TTS queue (AUD-C06 backpressure policy)
        self._tts_queue: queue.Queue = queue.Queue(maxsize=self.config.max_queue_size)
        self._tts_worker_thread: Optional[threading.Thread] = None
        self._is_running = False

        # In-flight task tracking to prevent shutdown race conditions
        self._in_flight_lock = threading.Lock()
        self._in_flight_count = 0

        # In-memory audio stream handle & bounded utterance PCM buffer for SER
        self._push_stream: Optional[speechsdk.audio.PushAudioInputStream] = None
        self._audio_buffer_lock = threading.Lock()
        self._utterance_audio_buffer = bytearray()

        # Diagnostic state
        self._first_partial_time: Optional[float] = None
        self._tts_first_audio_time: Optional[float] = None
        self._current_job: Optional[dict] = None

        # Underlying Azure SDK components
        self._recognizer: Optional[speechsdk.SpeechRecognizer] = None
        self._synthesizer: Optional[speechsdk.SpeechSynthesizer] = None

        self._initialize_azure_clients()

    def _initialize_azure_clients(self) -> None:
        """Initializes Azure SpeechRecognizer and SpeechSynthesizer."""
        # 1. Speech Recognition Setup
        stt_speech_config = speechsdk.SpeechConfig(
            subscription=self.credentials.speech_key,
            region=self.credentials.speech_region,
        )
        stt_speech_config.speech_recognition_language = self.config.source_language

        # Apply segmentation silence threshold (AUD-C05)
        stt_speech_config.set_property(
            speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
            self.config.segmentation_silence_ms,
        )

        if self.audio_source == "microphone":
            audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
        else:
            # Standard 16kHz, 16-bit Mono PCM for streaming voice calling
            stream_format = speechsdk.audio.AudioStreamFormat(
                samples_per_second=16000,
                bits_per_sample=16,
                channels=1,
            )
            self._push_stream = speechsdk.audio.PushAudioInputStream(stream_format=stream_format)
            audio_config = speechsdk.audio.AudioConfig(stream=self._push_stream)

        self._recognizer = speechsdk.SpeechRecognizer(
            speech_config=stt_speech_config,
            audio_config=audio_config,
        )

        self._recognizer.recognizing.connect(self._handle_recognizing)
        self._recognizer.recognized.connect(self._handle_recognized)
        self._recognizer.canceled.connect(self._handle_recognition_canceled)

        # 2. Text-to-Speech Setup
        tts_speech_config = speechsdk.SpeechConfig(
            subscription=self.credentials.speech_key,
            region=self.credentials.speech_region,
        )
        tts_speech_config.speech_synthesis_language = self.config.tts_language
        tts_speech_config.speech_synthesis_voice_name = self.config.tts_voice
        tts_speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
        )

        if self.audio_source == "microphone":
            self._synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=tts_speech_config
            )
        else:
            self._synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=tts_speech_config,
                audio_config=None,
            )

        self._synthesizer.synthesizing.connect(self._handle_synthesizing_chunk)

    # -------------------------------------------------------------------------
    # Stream Ingestion API (for WebSocket / Network calls)
    # -------------------------------------------------------------------------

    def write_audio_chunk(self, data: bytes) -> None:
        """Pushes raw PCM audio bytes into the recognition stream and SER buffer."""
        if not self._is_running:
            return

        with self._audio_buffer_lock:
            self._utterance_audio_buffer.extend(data)
            limit = (
                MAX_UTTERANCE_PCM_BYTES
                if self._first_partial_time is not None
                else PREROLL_PCM_BYTES
            )
            if len(self._utterance_audio_buffer) > limit:
                del self._utterance_audio_buffer[:-limit]

        if self._push_stream:
            self._push_stream.write(data)

    def end_stream(self) -> None:
        """Signals end-of-input to the audio stream without stopping the pipeline."""
        if self._push_stream:
            self._push_stream.close()

    # -------------------------------------------------------------------------
    # Asynchronous TTS Worker Thread (AUD-C01, AUD-C06)
    # -------------------------------------------------------------------------

    def _tts_worker(self) -> None:
        """Consumes translation jobs sequentially. Exits only on None sentinel."""
        while True:
            job = self._tts_queue.get()
            if job is None:
                self._tts_queue.task_done()
                break

            translated_text = job["translated_text"]
            self._current_job = job
            self._tts_first_audio_time = None
            tts_start_time = time.perf_counter()

            try:
                result = self._synthesizer.speak_text_async(translated_text).get()
                completed_time = time.perf_counter()
                total_tts_time = completed_time - tts_start_time

                if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                    ttfa = (
                        self._tts_first_audio_time - tts_start_time
                        if self._tts_first_audio_time
                        else 0.0
                    )

                    if self.audio_source == "stream" and self._on_audio_chunk:
                        if result.audio_data and len(result.audio_data) > 0:
                            self._on_audio_chunk(result.audio_data)

                    if self._on_synthesis_completed:
                        self._on_synthesis_completed(translated_text, total_tts_time, ttfa)

                    if self._on_metrics:
                        metrics = {
                            "asr_stream_ms": job.get("asr_stream_ms", 0.0),
                            "translation_ms": job.get("translation_ms", 0.0),
                            "queue_wait_ms": round((tts_start_time - job["enqueue_time"]) * 1000, 1),
                            "ttfa_ms": round(ttfa * 1000, 1),
                            "tts_total_ms": round(total_tts_time * 1000, 1),
                            "e2e_pipeline_ms": round((completed_time - job["final_time"]) * 1000, 1),
                        }
                        self._on_metrics(metrics)

                elif result.reason == speechsdk.ResultReason.Canceled:
                    cancellation = speechsdk.SpeechSynthesisCancellationDetails(result)
                    err = SynthesisError(
                        f"Azure TTS canceled: {cancellation.reason} - {cancellation.error_details}"
                    )
                    self._dispatch_error("TTS", err)

            except Exception as exc:
                self._dispatch_error("TTS_Worker", exc)
            finally:
                self._current_job = None
                self._tts_queue.task_done()

    def _handle_synthesizing_chunk(self, event: speechsdk.SpeechSynthesisEventArgs) -> None:
        """Records Time-To-First-Audio (TTFA) on initial synthesized buffer emission."""
        if self._tts_first_audio_time is None:
            self._tts_first_audio_time = time.perf_counter()

    # -------------------------------------------------------------------------
    # STT Event Handlers (Non-Blocking)
    # -------------------------------------------------------------------------

    def _handle_recognizing(self, event: speechsdk.SpeechRecognitionEventArgs) -> None:
        """Dispatches streaming partial transcriptions without blocking."""
        text = event.result.text.strip()
        if text:
            if self._first_partial_time is None:
                self._first_partial_time = time.perf_counter()
            if self._on_partial:
                self._on_partial(text)

    def _handle_recognized(self, event: speechsdk.SpeechRecognitionEventArgs) -> None:
        """Handles finalized utterances, runs SER, initiates translation, and enqueues TTS."""
        if event.result.reason != speechsdk.ResultReason.RecognizedSpeech:
            return

        final_text = event.result.text.strip()
        if not final_text:
            return

        with self._in_flight_lock:
            self._in_flight_count += 1

        final_time = time.perf_counter()
        asr_stream_ms = (
            round((final_time - self._first_partial_time) * 1000, 1)
            if self._first_partial_time is not None
            else 0.0
        )
        self._first_partial_time = None

        # Snapshot and reset utterance audio buffer for <5ms acoustic SER
        with self._audio_buffer_lock:
            utterance_pcm = bytes(self._utterance_audio_buffer)
            self._utterance_audio_buffer.clear()

        if self._on_final:
            self._on_final(final_text, final_time)

        if self._on_ser and utterance_pcm:
            try:
                ser_result = self._ser.analyze(utterance_pcm)
                self._on_ser(ser_result)
            except Exception as ser_exc:
                logger.warning("SER analysis skipped due to error: %s", ser_exc)

        try:
            # 1. Translation with bounded timeout and exception isolation (AUD-C04)
            source_lang = self.config.source_language.split("-")[0]
            translated_text, translation_latency = self._translator.translate(
                text=final_text,
                source_lang=source_lang,
                target_lang=self.config.target_language,
                timeout=self.config.translation_timeout_seconds,
            )
            if self._on_translation:
                self._on_translation(final_text, translated_text, translation_latency)

            # 2. Non-blocking queue handoff with drop-oldest eviction policy (AUD-C06)
            job = {
                "source_text": final_text,
                "translated_text": translated_text,
                "final_time": final_time,
                "enqueue_time": time.perf_counter(),
                "asr_stream_ms": asr_stream_ms,
                "translation_ms": round(translation_latency * 1000, 1),
            }

            try:
                self._tts_queue.put_nowait(job)
            except queue.Full:
                try:
                    dropped = self._tts_queue.get_nowait()
                    self._tts_queue.task_done()
                    logger.warning(
                        "TTS queue capacity reached (%d). Dropped oldest utterance: '%s'",
                        self.config.max_queue_size,
                        dropped.get("translated_text"),
                    )
                except queue.Empty:
                    pass
                self._tts_queue.put_nowait(job)

        except TranslationError as exc:
            self._dispatch_error("Translation", exc)
        except Exception as exc:
            self._dispatch_error("Pipeline_Recognized", exc)
        finally:
            with self._in_flight_lock:
                self._in_flight_count -= 1

    def _handle_recognition_canceled(self, event: speechsdk.SpeechRecognitionCanceledEventArgs) -> None:
        """Captures network or authentication cancellations from Azure STT."""
        details = event.cancellation_details
        if details.reason == speechsdk.CancellationReason.EndOfStream:
            logger.debug("Azure STT stream reached EndOfStream normally.")
            return

        err = RecognitionError(f"Azure STT canceled: {details.reason} - {details.error_details}")
        self._dispatch_error("STT", err)

    def _dispatch_error(self, stage: str, exc: Exception) -> None:
        """Routes errors to external handlers or fallback logging."""
        logger.error("[%s Error] %s", stage, exc)
        if self._on_error:
            self._on_error(stage, exc)

    # -------------------------------------------------------------------------
    # Lifecycle Management (AUD-C07)
    # -------------------------------------------------------------------------

    def start(self) -> None:
        """Starts the dedicated TTS worker thread and asynchronous continuous recognition."""
        if self._is_running:
            return

        self._is_running = True
        with self._audio_buffer_lock:
            self._utterance_audio_buffer.clear()

        self._tts_worker_thread = threading.Thread(
            target=self._tts_worker,
            name=f"TTSWorker-{self.config.source_language}-to-{self.config.target_language}",
            daemon=True,
        )
        self._tts_worker_thread.start()

        self._recognizer.start_continuous_recognition_async().get()
        logger.info(
            "SpeechPipeline started [%s -> %s | source: %s]",
            self.config.source_language,
            self.config.target_language,
            self.audio_source,
        )

    def stop(self, drain_timeout: float = 6.0) -> None:
        """Stops recognition asynchronously, flushes pending audio, and shuts down the worker."""
        if not self._is_running:
            return

        logger.info("Stopping SpeechPipeline...")
        self._is_running = False

        if self._push_stream:
            self._push_stream.close()

        if self._recognizer:
            self._recognizer.stop_continuous_recognition_async().get()

        # Wait for any in-flight translation or synthesis to complete
        drain_start = time.perf_counter()
        while (time.perf_counter() - drain_start) < drain_timeout:
            with self._in_flight_lock:
                busy = (self._in_flight_count > 0)
            if not busy and self._tts_queue.empty() and self._current_job is None:
                break
            time.sleep(0.05)

        # Terminate TTS worker thread via sentinel
        self._tts_queue.put(None)
        if self._tts_worker_thread and self._tts_worker_thread.is_alive():
            self._tts_worker_thread.join(timeout=drain_timeout)

        with self._audio_buffer_lock:
            self._utterance_audio_buffer.clear()

        logger.info("SpeechPipeline stopped cleanly.")