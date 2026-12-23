import os
import queue
import threading
import time

import azure.cognitiveservices.speech as speechsdk
import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

SPEECH_LANGUAGE = "ru-RU"

TRANSLATION_FROM = "ru"
TRANSLATION_TO = "en"

TTS_LANGUAGE = "en-US"
TTS_VOICE = "en-US-JennyNeural"

TTS_QUEUE_MAXSIZE = 5

# ---------------------------------------------------------
# AZURE CREDENTIALS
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
# SPEECH RECOGNITION CONFIGURATION
# ---------------------------------------------------------

speech_config = speechsdk.SpeechConfig(
    subscription=speech_key,
    region=speech_region,
)
speech_config.speech_recognition_language = SPEECH_LANGUAGE

audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)

recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config,
)

# ---------------------------------------------------------
# TEXT-TO-SPEECH CONFIGURATION
# ---------------------------------------------------------

tts_config = speechsdk.SpeechConfig(
    subscription=speech_key,
    region=speech_region,
)
tts_config.speech_synthesis_language = TTS_LANGUAGE
tts_config.speech_synthesis_voice_name = TTS_VOICE

tts = speechsdk.SpeechSynthesizer(
    speech_config=tts_config
)

# ---------------------------------------------------------
# ASYNCHRONOUS TTS WORKER & QUEUE (AUD-C01, AUD-C06)
# ---------------------------------------------------------

tts_queue = queue.Queue(maxsize=TTS_QUEUE_MAXSIZE)
tts_first_audio_time = None
current_job = None


def on_tts_audio(event):
    global tts_first_audio_time
    if tts_first_audio_time is None:
        tts_first_audio_time = time.perf_counter()


tts.synthesizing.connect(on_tts_audio)


def tts_worker():
    global tts_first_audio_time, current_job

    while True:
        job = tts_queue.get()
        if job is None:
            tts_queue.task_done()
            break

        translated_text = job["text"]
        current_final_time = job["final_time"]
        enqueue_time = job["enqueue_time"]
        current_job = job

        tts_start_time = time.perf_counter()
        tts_first_audio_time = None
        queue_wait_time = tts_start_time - enqueue_time

        print()
        print("=" * 70)
        print("STARTING ENGLISH TTS PLAYBACK")
        print(f"Text: {translated_text}")
        print(f"Queue wait time: {queue_wait_time:.3f}s | Queue depth: {tts_queue.qsize()}")

        try:
            result = tts.speak_text_async(translated_text).get()
            tts_end_time = time.perf_counter()
            total_tts_time = tts_end_time - tts_start_time

            if tts_first_audio_time is not None:
                tts_ttfa = tts_first_audio_time - tts_start_time
                final_to_first_audio = tts_first_audio_time - current_final_time
                print(f"TTS time to first audio (TTFA): {tts_ttfa:.3f}s")
                print(f"FINAL -> FIRST ENGLISH AUDIO: {final_to_first_audio:.3f}s")
            else:
                print("TTS time to first audio: Not measured")

            print(f"Total TTS playback time: {total_tts_time:.3f}s")

            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                print("TTS status: SUCCESS")
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation = speechsdk.SpeechSynthesisCancellationDetails(result)
                print(f"TTS status: CANCELED ({cancellation.reason}) - {cancellation.error_details}")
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
# TRANSLATION FUNCTION (AUD-C04)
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

    translated_text = response.json()[0]["translations"][0]["text"]
    return translated_text, translation_time


# ---------------------------------------------------------
# RECOGNIZED SPEECH CALLBACK (NON-BLOCKING)
# ---------------------------------------------------------

def on_recognized(event):
    if event.result.reason != speechsdk.ResultReason.RecognizedSpeech:
        return

    russian_text = event.result.text.strip()
    if not russian_text:
        return

    current_final_time = time.perf_counter()

    print()
    print("=" * 70)
    print("RUSSIAN FINAL")
    print(russian_text)

    # 1. Translation with exception safety (AUD-C04)
    try:
        translated_text, translation_latency = translate_text(russian_text)
        translation_complete_time = time.perf_counter()
        final_to_translation = translation_complete_time - current_final_time

        print()
        print("ENGLISH TRANSLATION")
        print(translated_text)
        print(f"Translation latency: {translation_latency:.3f}s")
        print(f"FINAL -> translation complete: {final_to_translation:.3f}s")

    except Exception as exc:
        print(f"[Translation Error] Failed translating utterance: {exc}")
        print("=" * 70)
        return

    # 2. Non-blocking queue handoff with drop-oldest policy (AUD-C01, AUD-C06)
    job = {
        "text": translated_text,
        "final_time": current_final_time,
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
# PARTIAL SPEECH CALLBACK
# ---------------------------------------------------------

def on_recognizing(event):
    text = event.result.text.strip()
    if text:
        print(f"\rRussian partial: {text}", end="", flush=True)


# ---------------------------------------------------------
# CONNECT CALLBACKS
# ---------------------------------------------------------

recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)

# ---------------------------------------------------------
# LIFECYCLE MANAGEMENT (AUD-C07)
# ---------------------------------------------------------

print()
print("=" * 70)
print("SEAMLESS — RUSSIAN -> ENGLISH V1.1 (ASYNC STABILIZED)")
print("=" * 70)
print("Speak naturally in Russian.")
print("Azure will recognize speech and enqueue English synthesis.")
print("Press ENTER to stop.")
print()

# Non-blocking async start
recognizer.start_continuous_recognition_async().get()

try:
    input()
finally:
    print("\nStopping recognition...")
    recognizer.stop_continuous_recognition_async().get()

    print("Flushing pending TTS playback...")
    tts_queue.join()

    print("Terminating TTS worker...")
    tts_queue.put(None)
    tts_thread.join(timeout=5.0)

    print("Recognition and playback stopped cleanly.")