"""
Seamless - Unified Speech Pipeline Verification Harness
Tests app.services.speech.pipeline.SpeechPipeline for both language directions.
"""

import sys
import time

from app.services.speech.config import PipelineConfig
from app.services.speech.pipeline import SpeechPipeline


def run_pipeline(config: PipelineConfig, direction_label: str) -> None:
    print("\n" + "=" * 70)
    print(f"SEAMLESS UNIFIED PIPELINE TEST: {direction_label}")
    print("=" * 70)
    print(f"Source Language : {config.source_language}")
    print(f"Target Language : {config.target_language}")
    print(f"TTS Voice       : {config.tts_voice}")
    print(f"Silence Timeout : {config.segmentation_silence_ms}ms")
    print("=" * 70)
    print("Speak naturally into your microphone.")
    print("WEAR HEADPHONES to prevent speaker-to-mic feedback loops (AUD-C02).")
    print("Press ENTER to terminate the session.\n")

    def on_partial(text: str) -> None:
        print(f"\rPartial: {text}", end="", flush=True)

    def on_final(text: str, timestamp: float) -> None:
        print(f"\n\n[{time.strftime('%H:%M:%S')}] FINAL ({config.source_language}):")
        print(f"  {text}")

    def on_translation(source_text: str, translated_text: str, latency: float) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] TRANSLATION ({config.target_language}) [latency: {latency:.3f}s]:")
        print(f"  {translated_text}")

    def on_synthesis_completed(text: str, total_time: float, ttfa: float) -> None:
        ttfa_str = f"{ttfa:.3f}s" if ttfa > 0 else "N/A"
        print(f"[{time.strftime('%H:%M:%S')}] TTS COMPLETED [playback: {total_time:.3f}s | TTFA: {ttfa_str}]")

    def on_error(stage: str, error: Exception) -> None:
        print(f"\n[ERROR - {stage}] {error}", file=sys.stderr)

    pipeline = SpeechPipeline(
        config=config,
        on_partial=on_partial,
        on_final=on_final,
        on_translation=on_translation,
        on_synthesis_completed=on_synthesis_completed,
        on_error=on_error,
    )

    pipeline.start()

    try:
        input()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        print("\nStopping pipeline and draining pending audio...")
        pipeline.stop(drain_timeout=5.0)
        print("Pipeline stopped cleanly.")


def main() -> None:
    print("=" * 50)
    print("Select Translation Direction:")
    print("  1. English -> Russian (en-US -> ru-RU Svetlana)")
    print("  2. Russian -> English (ru-RU -> en-US Jenny)")
    print("=" * 50)

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        config = PipelineConfig.english_to_russian()
        run_pipeline(config, "English -> Russian")
    elif choice == "2":
        config = PipelineConfig.russian_to_english()
        run_pipeline(config, "Russian -> English")
    else:
        print("Invalid choice. Exiting.")


if __name__ == "__main__":
    main()