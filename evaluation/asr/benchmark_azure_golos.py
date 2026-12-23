
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv
from jiwer import wer, cer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "asr" / "azure_golos_test_results"
AUDIO_DIR = RESULTS_DIR / "audio"
MANIFEST_PATH = RESULTS_DIR / "golos_sample_manifest.csv"

CSV_PATH = RESULTS_DIR / "azure_golos_predictions.csv"
JSON_PATH = RESULTS_DIR / "azure_golos_summary.json"

load_dotenv(PROJECT_ROOT / ".env")

SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION")
SPEECH_ENDPOINT = os.getenv("AZURE_SPEECH_ENDPOINT")

if not SPEECH_KEY or not SPEECH_REGION:
    raise RuntimeError(
        "Missing AZURE_SPEECH_KEY or AZURE_SPEECH_REGION in .env"
    )


def create_speech_config():
    config = speechsdk.SpeechConfig(
        subscription=SPEECH_KEY,
        region=SPEECH_REGION,
    )

    # Use the same Russian language as the Golos references.
    config.speech_recognition_language = "ru-RU"

    # Include the endpoint only if it is configured.
    # The SDK's region-based configuration is used otherwise.
    return config


def transcribe_file(audio_path: Path):
    speech_config = create_speech_config()
    audio_config = speechsdk.audio.AudioConfig(filename=str(audio_path))
    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    start = time.perf_counter()
    result = recognizer.recognize_once_async().get()
    elapsed = time.perf_counter() - start

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        return result.text.strip(), elapsed, None

    if result.reason == speechsdk.ResultReason.NoMatch:
        return "", elapsed, "NoMatch"

    if result.reason == speechsdk.ResultReason.Canceled:
        details = speechsdk.CancellationDetails(result)
        message = f"{details.reason}: {details.error_details or ''}"
        return "", elapsed, message

    return "", elapsed, str(result.reason)


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("Manifest is empty. No benchmark can be run.")

    rows = rows[:20]
    output_rows = []
    references = []
    predictions = []
    total_audio_seconds = 0.0
    total_latency_seconds = 0.0
    failures = 0

    print(f"Azure Speech benchmark: {len(rows)} recordings")
    print("Language: ru-RU")
    print("-" * 60)

    for index, row in enumerate(rows, start=1):
        audio_path = RESULTS_DIR / row["audio_file"]
        reference = row["reference"].strip()
        duration = float(row["duration_seconds"])

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file missing: {audio_path}")

        prediction, latency, error = transcribe_file(audio_path)

        total_audio_seconds += duration
        total_latency_seconds += latency

        if error:
            failures += 1
            print(f"[{index}/{len(rows)}] FAILED: {error}")
        else:
            print(
                f"[{index}/{len(rows)}] "
                f"latency={latency:.2f}s | "
                f"reference={reference[:65]!r} | "
                f"prediction={prediction[:65]!r}"
            )

        references.append(reference)
        predictions.append(prediction)

        output_rows.append({
            "sample_id": row["sample_id"],
            "audio_file": row["audio_file"],
            "duration_seconds": duration,
            "reference": reference,
            "prediction": prediction,
            "latency_seconds": round(latency, 4),
            "error": error or "",
        })

    # WER/CER are calculated on all reference-valid samples.
    # Failed/NoMatch recognitions count as empty predictions.
    final_wer = wer(references, predictions)
    final_cer = cer(references, predictions)

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    summary = {
        "model": "Azure AI Speech-to-Text",
        "dataset": "bond005/sberdevices_golos_10h_crowd",
        "split": "test",
        "language": "ru-RU",
        "evaluated_samples": len(output_rows),
        "failed_samples": failures,
        "wer": final_wer,
        "cer": final_cer,
        "audio_seconds": round(total_audio_seconds, 3),
        "total_recognition_wall_seconds": round(total_latency_seconds, 3),
        "average_latency_seconds": round(
            total_latency_seconds / len(output_rows), 4
        ),
        "real_time_factor": round(
            total_latency_seconds / total_audio_seconds, 4
        ) if total_audio_seconds else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "csv_file": str(CSV_PATH),
    }

    with JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("AZURE GOLOS BENCHMARK SUMMARY")
    print(f"Samples: {len(output_rows)}")
    print(f"Failures: {failures}")
    print(f"WER: {final_wer:.2%}")
    print(f"CER: {final_cer:.2%}")
    print(f"Total audio: {total_audio_seconds:.2f}s")
    print(f"Total recognition time: {total_latency_seconds:.2f}s")
    print(f"Average latency: {summary['average_latency_seconds']:.2f}s")
    print(f"Real-time factor: {summary['real_time_factor']}")
    print(f"\nCSV: {CSV_PATH}")
    print(f"JSON: {JSON_PATH}")


if __name__ == "__main__":
    main()
