"""
Seamless - Bidirectional Call Session Verification Harness
Validates concurrent two-way routing, translation, and audio byte dispatch
between English and Russian participants using in-memory streams.
"""

import os
import sys
import time
import wave

import azure.cognitiveservices.speech as speechsdk

from app.services.speech.config import AzureCredentials
from app.services.speech.session import CallSession

RUSSIAN_SAMPLE_WAV = os.path.join(
    "evaluation", "asr", "azure_golos_test_results", "audio", "golos_001.wav"
)
ENGLISH_SAMPLE_WAV = os.path.join(
    "evaluation", "asr", "azure_golos_test_results", "audio", "sample_en.wav"
)


def ensure_english_sample_audio(credentials: AzureCredentials) -> None:
    """Generates a standard 16kHz 16-bit mono PCM sample if one does not exist."""
    if os.path.exists(ENGLISH_SAMPLE_WAV):
        return

    print("Generating reference 16kHz English sample for test suite...")
    speech_config = speechsdk.SpeechConfig(
        subscription=credentials.speech_key,
        region=credentials.speech_region,
    )
    speech_config.speech_synthesis_language = "en-US"
    speech_config.speech_synthesis_voice_name = "en-US-JennyNeural"
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
    )

    audio_output = speechsdk.audio.AudioOutputConfig(filename=ENGLISH_SAMPLE_WAV)
    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config, audio_config=audio_output
    )

    sample_phrase = "Hello, I am testing the real-time translation call."
    result = synthesizer.speak_text_async(sample_phrase).get()

    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        raise RuntimeError(f"Failed to generate English sample WAV: {result.reason}")
    print(f"English sample saved to {ENGLISH_SAMPLE_WAV}\n")


def stream_wav_file(session: CallSession, lang: str, wav_path: str) -> None:
    """Streams a WAV file in 100ms chunks followed by 800ms of silence for segmentation."""
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate = wf.getframerate()
        chunk_frames = int(framerate * 0.1)

        while True:
            data = wf.readframes(chunk_frames)
            if not data:
                break
            session.push_audio(lang, data)
            time.sleep(0.08)

    # 800ms trailing silence to trigger Azure 700ms segmentation
    silence_frame = b"\x00" * int(framerate * channels * sample_width * 0.1)
    for _ in range(8):
        session.push_audio(lang, silence_frame)
        time.sleep(0.05)


def run_bidirectional_session_test() -> None:
    credentials = AzureCredentials.from_env()

    if not os.path.exists(RUSSIAN_SAMPLE_WAV):
        print(f"[Error] Russian audio file not found at: {RUSSIAN_SAMPLE_WAV}", file=sys.stderr)
        return

    ensure_english_sample_audio(credentials)

    print("=" * 70)
    print("SEAMLESS BIDIRECTIONAL CALL SESSION TEST")
    print("=" * 70)
    print("Session ID         : test-room-01")
    print("Track A (EN -> RU) : Siddharth (en-US) -> Anna (ru Svetlana)")
    print("Track B (RU -> EN) : Anna (ru-RU) -> Siddharth (en Jenny)")
    print("Audio Pipeline     : Dual In-Memory Streams (Physical Hardware Bypassed)")
    print("=" * 70)

    # Event stores for verification assertions
    events = {
        "transcripts_en": [],
        "transcripts_ru": [],
        "translations_to_ru": [],
        "translations_to_en": [],
        "audio_bytes_ru": bytearray(),
        "audio_bytes_en": bytearray(),
    }

    def on_transcript(speaker_lang: str, target_lang: str, text: str, is_final: bool) -> None:
        if is_final:
            key = f"transcripts_{speaker_lang}"
            events[key].append(text)
            print(f"\n[{time.strftime('%H:%M:%S')}] FINAL TRANSCRIPT [{speaker_lang.upper()}]: {text}")
        else:
            print(f"\r[{speaker_lang.upper()} Partial] {text}", end="", flush=True)

    def on_translation(speaker_lang: str, target_lang: str, trans_text: str, latency: float) -> None:
        key = f"translations_to_{target_lang}"
        events[key].append(trans_text)
        print(f"[{time.strftime('%H:%M:%S')}] TRANSLATION [{target_lang.upper()}] (latency: {latency:.3f}s): {trans_text}")

    def on_audio_output(recipient_lang: str, audio_bytes: bytes) -> None:
        key = f"audio_bytes_{recipient_lang}"
        events[key].extend(audio_bytes)
        print(f"[{time.strftime('%H:%M:%S')}] AUDIO DISPATCHED -> [{recipient_lang.upper()} Participant]: {len(audio_bytes)} bytes")

    def on_session_error(track_id: str, stage: str, exc: Exception) -> None:
        print(f"\n[SESSION ERROR - {track_id} - {stage}] {exc}", file=sys.stderr)

    session = CallSession(
        session_id="test-room-01",
        credentials=credentials,
        on_transcript_event=on_transcript,
        on_translation_event=on_translation,
        on_audio_output_event=on_audio_output,
        on_session_error=on_session_error,
    )

    session.start()

    try:
        # --- Turn 1: Siddharth speaks English ---
        print("\n--- TURN 1: Siddharth speaks English -> Anna receives Russian ---")
        stream_wav_file(session, "en", ENGLISH_SAMPLE_WAV)

        wait_start = time.perf_counter()
        while len(events["audio_bytes_ru"]) == 0 and (time.perf_counter() - wait_start) < 10.0:
            time.sleep(0.1)

        # --- Turn 2: Anna speaks Russian ---
        print("\n--- TURN 2: Anna speaks Russian -> Siddharth receives English ---")
        stream_wav_file(session, "ru", RUSSIAN_SAMPLE_WAV)

        wait_start = time.perf_counter()
        while len(events["audio_bytes_en"]) == 0 and (time.perf_counter() - wait_start) < 10.0:
            time.sleep(0.1)

        time.sleep(1.0)

    finally:
        print("\nStopping CallSession...")
        session.stop(drain_timeout=6.0)
        print("CallSession stopped cleanly.")

    # --- Assertion Verification ---
    print("\n" + "=" * 70)
    print("BIDIRECTIONAL CALL SESSION SUMMARY")
    print("=" * 70)
    print(f"Track A (EN -> RU) Transcripts   : {len(events['transcripts_en'])}")
    print(f"Track A (EN -> RU) Translations  : {len(events['translations_to_ru'])}")
    print(f"Track A Audio Dispatched to Anna : {len(events['audio_bytes_ru'])} bytes")
    print("-" * 70)
    print(f"Track B (RU -> EN) Transcripts   : {len(events['transcripts_ru'])}")
    print(f"Track B (RU -> EN) Translations  : {len(events['translations_to_en'])}")
    print(f"Track B Audio Dispatched to You  : {len(events['audio_bytes_en'])} bytes")
    print("=" * 70)

    track_a_success = len(events["translations_to_ru"]) > 0 and len(events["audio_bytes_ru"]) > 0
    track_b_success = len(events["translations_to_en"]) > 0 and len(events["audio_bytes_en"]) > 0

    if track_a_success and track_b_success:
        print("RESULT: SUCCESS - Bidirectional call session coordination verified.")
    else:
        print("RESULT: FAILURE - One or both translation tracks failed to dispatch.")
    print("=" * 70)


if __name__ == "__main__":
    run_bidirectional_session_test()