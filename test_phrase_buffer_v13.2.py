import os
import queue
import threading
import time

import azure.cognitiveservices.speech as speechsdk
import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SPEECH_LANGUAGE = "en-US"

TRANSLATION_FROM = "en"
TRANSLATION_TO = "ru"

TTS_LANGUAGE = "ru-RU"
TTS_VOICE = "ru-RU-SvetlanaNeural"

TTS_QUEUE_MAXSIZE = 5
SILENCE_DURATION_MS = "700"  # 0.7s Azure segmentation silence

# ---------------------------------------------------------
# TTS Queue & Synchronization State
# ---------------------------------------------------------

tts_queue = queue.Queue(maxsize=TTS_QUEUE_MAXSIZE)

tts_start_time = None
tts_first_audio_time = None
current_job = None

program_start = time.perf_counter()


def elapsed_time():
    return time.perf_counter() - program_start


# ---------------------------------------------------------
# Azure Credentials Verification
# ---------------------------------------------------------

speech_key = os.getenv("AZURE_SPEECH_KEY")
speech_region = os.getenv("AZURE_SPEECH_REGION")

translator_key = os.getenv("AZURE_TRANSLATOR_KEY")
translator_endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")
translator_region = os.getenv("AZURE_TRANSLATOR_REGION")

if not speech_key or not speech_region:
    raise RuntimeError("Missing AZURE_SPEECH_KEY or AZURE_SPEECH_REGION in .env")

if not translator_key or not translator_endpoint:
    raise RuntimeError("Missing AZURE_TRANSLATOR_KEY or AZURE_TRANSLATOR_ENDPOINT in .env")

# ---------------------------------------------------------
# Azure Speech STT Configuration (AUD-C05 applied)
# ---------------------------------------------------------

speech_config = speechsdk.SpeechConfig(
    subscription=speech_key,
    region=speech_region,
)
speech_config.speech_recognition_language = SPEECH_LANGUAGE

# Apply segmentation silence to Azure STT engine
speech_config.set_property(
    speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
    SILENCE_DURATION_MS,
)

audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)

recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config,
)

# ---------------------------------------------------------
# Azure Speech TTS Configuration
# ---------------------------------------------------------

tts_config = speechsdk.SpeechConfig(
    subscription=speech_key,
    region=speech_region,
)
tts_config.speech_synthesis_language = TTS_LANGUAGE
tts_config.speech_synthesis_voice_name = TTS_VOICE

tts_synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=tts_config
)


def on_tts_audio(event):
    global tts_first_audio_time
    if tts_first_audio_time is None:
        tts_first_audio_time = time.perf_counter()


tts_synthesizer.synthesizing.connect(on_tts_audio)

# ---------------------------------------------------------
# Azure Translator Function (AUD-C04 Protection)
# ---------------------------------------------------------

def translate_text(text):
    url = f"{translator_endpoint}/translate"

    params = {
        "api-version": "3.0",
        "from": TRANSLATION_FROM,
        "to": TRANSLATION_TO,
    }

    headers = {
        "Ocp-Apim-Subscription-Key": translator_key,
        "Content-Type": "application/json",
    }
    if translator_region:
        headers["Ocp-Apim-Subscription-Region"] = translator_region

    body = [{"text": text}]
    start_time = time.perf_counter()

    response = requests.post(
        url,
        params=params,
        headers=headers,
        json=body,
        timeout=8,
    )
    translation_time = time.perf_counter() - start_time
    response.raise_for_status()

    result = response.json()
    translated_text = result[0]["translations"][0]["text"]
    return translated_text, translation_time

# ---------------------------------------------------------
# TTS Worker Thread (AUD-C01, AUD-C06)
# ---------------------------------------------------------

def tts_worker():
    global tts_start_time, tts_first_audio_time, current_job

    while True:
        job = tts_queue.get()
        if job is None:
            tts_queue.task_done()
            break

        translated_text = job["text"]
        final_time = job["final_time"]
        enqueue_time = job["enqueue_time"]
        current_job = job

        tts_start_time = time.perf_counter()
        tts_first_audio_time = None
        queue_wait_time = tts_start_time - enqueue_time

        print()
        print("=" * 70)
        print("STARTING RUSSIAN TTS PLAYBACK")
        print(f"Text: {translated_text}")
        print(f"Queue wait time: {queue_wait_time:.3f}s | Queue depth: {tts_queue.qsize()}")

        try:
            result = tts_synthesizer.speak_text_async(translated_text).get()
            total_tts_time = time.perf_counter() - tts_start_time

            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                if tts_first_audio_time is not None:
                    ttfa = tts_first_audio_time - tts_start_time
                    final_to_first = tts_first_audio_time - final_time
                    print(f"TTS time to first audio (TTFA): {ttfa:.3f}s")
                    print(f"FINAL -> FIRST RUSSIAN AUDIO: {final_to_first:.3f}s")
                else:
                    print("TTS time to first audio: Not measured")

                print(f"Total TTS playback time: {total_tts_time:.3f}s")
                print("TTS status: SUCCESS")

            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation = speechsdk.SpeechSynthesisCancellationDetails(result)
                print(f"TTS CANCELED: {cancellation.reason} - {cancellation.error_details}")
            else:
                print("TTS status:", result.reason)

        except Exception as exc:
            print(f"[TTS Worker Exception] Playback failed: {exc}")
        finally:
            print("=" * 70)
            current_job = None
            tts_queue.task_done()


tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

# ---------------------------------------------------------
# Recognition Event Handlers
# ---------------------------------------------------------

def on_recognizing(event):
    text = event.result.text.strip()
    if text:
        print(f"\rEnglish partial: {text}", end="", flush=True)


def on_recognized(event):
    if event.result.reason != speechsdk.ResultReason.RecognizedSpeech:
        return

    final_text = event.result.text.strip()
    if not final_text:
        return

    final_time = time.perf_counter()

    print()
    print("=" * 70)
    print(f"[{elapsed_time():.2f}s] ENGLISH FINAL")
    print(final_text)

    # 1. Translation with exception safety
    try:
        translated_text, translation_time = translate_text(final_text)
        print()
        print("RUSSIAN TRANSLATION")
        print(translated_text)
        print(f"Translation latency: {translation_time:.3f}s")
    except Exception as error:
        print(f"[Translation Error] Failed translating '{final_text}': {error}")
        print("=" * 70)
        return

    # 2. Non-blocking enqueue with drop-oldest policy (AUD-C06)
    job = {
        "text": translated_text,
        "final_time": final_time,
        "enqueue_time": time.perf_counter(),
    }

    try:
        tts_queue.put_nowait(job)
        print(f"Enqueued translation for playback. Queue depth: {tts_queue.qsize()}")
    except queue.Full:
        try:
            dropped = tts_queue.get_nowait()
            tts_queue.task_done()
            print(f"[Queue Warning] Capacity exceeded. Dropped oldest utterance: '{dropped['text']}'")
        except queue.Empty:
            pass
        tts_queue.put_nowait(job)

    print("=" * 70)


# ---------------------------------------------------------
# Connect Events
# ---------------------------------------------------------

recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)

# ---------------------------------------------------------
# Lifecycle & Execution
# ---------------------------------------------------------

print("=" * 70)
print("SEAMLESS — ENGLISH -> RUSSIAN V13.2 (ASYNC STABILIZED)")
print("=" * 70)
print(f"Segmentation Silence: {SILENCE_DURATION_MS}ms")
print("Speak naturally in English.")
print("Azure will recognize speech and enqueue Russian synthesis.")
print("Press ENTER to stop.")
print()

recognizer.start_continuous_recognition_async().get()

try:
    input()
except (KeyboardInterrupt, EOFError):
    pass
finally:
    print("\nStopping recognition...")
    recognizer.stop_continuous_recognition_async().get()

    print("Flushing pending TTS playback...")
    tts_queue.join()

    print("Terminating TTS worker...")
    tts_queue.put(None)
    tts_thread.join(timeout=5.0)

    print("Recognition and playback stopped cleanly.")