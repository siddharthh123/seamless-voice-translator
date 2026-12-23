"""
Seamless - In-Memory Stream Pipeline Verification Harness
Tests PushAudioInputStream ingestion and raw audio output interception.
"""

import os
import sys
import time
import wave

from app.services.speech.config import PipelineConfig
from app.services.speech.pipeline import SpeechPipeline

# Target sample recording from the documented Azure Golos pilot
SAMPLE_WAV_PATH = os.path.join(
    "evaluation", "asr", "azure_golos_test_results", "audio", "golos_001.wav"
)


def test_streaming_pipeline():
    if not os.path.exists(SAMPLE_WAV_PATH):
        print(f"[Error] Test audio file not found at: {SAMPLE_WAV_PATH}", file=sys.stderr)
        return

    print("=" * 70)
    print("SEAMLESS IN-MEMORY STREAM VERIFICATION TEST")
    print("=" * 70)
    print(f"Feeding Audio File : {SAMPLE_WAV_PATH}")
    print("Pipeline Mode      : audio_source='stream'")
    print("Direction          : Russian -> English (ru-RU -> en-US Jenny)")
    print("Physical Speakers  : DISABLED (In-memory byte capture)")
    print("=" * 70)

    # Event tracking containers
    partial_results = []
    final_results = []
    translations = []
    captured_audio_bytes = bytearray()

    def on_partial(text: str) -> None:
        partial_results.append(text)
        print(f"\r[Stream Partial] {text}", end="", flush=True)

    def on_final(text: str, timestamp: float) -> None:
        final_results.append(text)
        print(f"\n\n[{time.strftime('%H:%M:%S')}] FINAL TRANSCRIPT (ru-RU):")
        print(f"  {text}")

    def on_translation(source_text: str, translated_text: str, latency: float) -> None:
        translations.append(translated_text)
        print(f"[{time.strftime('%H:%M:%S')}] TRANSLATION (en) [latency: {latency:.3f}s]:")
        print(f"  {translated_text}")

    def on_synthesis_completed(text: str, total_time: float, ttfa: float) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] TTS COMPLETED [latency: {total_time:.3f}s | TTFA: {ttfa:.3f}s]")

    def on_audio_chunk(data: bytes) -> None:
        captured_audio_bytes.extend(data)
        print(f"[{time.strftime('%H:%M:%S')}] CAPTURED SYNTHESIZED AUDIO BYTES: {len(data)} bytes")

    def on_error(stage: str, error: Exception) -> None:
        print(f"\n[STREAM ERROR - {stage}] {error}", file=sys.stderr)

    # 1. Instantiate Russian -> English pipeline in stream mode
    config = PipelineConfig.russian_to_english()
    pipeline = SpeechPipeline(
        config=config,
        audio_source="stream",
        on_partial=on_partial,
        on_final=on_final,
        on_translation=on_translation,
        on_synthesis_completed=on_synthesis_completed,
        on_audio_chunk=on_audio_chunk,
        on_error=on_error,
    )

    pipeline.start()

    # 2. Read and stream WAV audio in simulated real-time 100ms chunks
    try:
        with wave.open(SAMPLE_WAV_PATH, "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()

            print(f"\nWAV Format: {framerate}Hz, {channels} channel(s), {sample_width * 8}-bit")

            # 100ms frame chunk size: framerate * channels * sample_width * 0.1
            chunk_size = int(framerate * channels * sample_width * 0.1)

            print("Streaming audio chunks into pipeline...")
            while True:
                data = wf.readframes(int(framerate * 0.1))
                if not data:
                    break
                pipeline.write_audio_chunk(data)
                # Sleep briefly to simulate natural conversational speech delivery
                time.sleep(0.08)

        print("\nFinished writing audio frames to push stream.")
        print("Waiting for transcription, translation, and synthesis to complete...")

        # Wait up to 10 seconds for asynchronous processing to finish
        wait_start = time.perf_counter()
        while len(translations) == 0 and (time.perf_counter() - wait_start) < 10.0:
            time.sleep(0.2)

    finally:
        print("\nStopping pipeline...")
        pipeline.stop(drain_timeout=5.0)
        print("Pipeline stopped.")

    # 3. Post-Test Verification Assertions
    print("\n" + "=" * 70)
    print("STREAMING TEST SUMMARY")
    print("=" * 70)
    print(f"Total Final Transcripts Produced : {len(final_results)}")
    print(f"Total Translations Produced      : {len(translations)}")
    print(f"Total Synthesized Audio Captured : {len(captured_audio_bytes)} bytes")

    if len(final_results) > 0 and len(captured_audio_bytes) > 0:
        print("RESULT: SUCCESS - Stream ingestion and audio byte capture verified.")
    else:
        print("RESULT: FAILURE - Ingestion or audio capture failed.")
    print("=" * 70)


if __name__ == "__main__":
    test_streaming_pipeline()