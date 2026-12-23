import os
import time

import requests
import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


# -----------------------------
# 1. Speech-to-Text
# -----------------------------

speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

speech_config.speech_recognition_language = "en-US"

audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)

recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config,
)

print("Speak something in English...")

stt_start = time.perf_counter()

result = recognizer.recognize_once()

stt_end = time.perf_counter()

if result.reason != speechsdk.ResultReason.RecognizedSpeech:
    print("Speech recognition failed.")
    print("Reason:", result.reason)
    exit()


english_text = result.text

stt_time = stt_end - stt_start

print("English:", english_text)
print(f"STT time: {stt_time:.2f} seconds")


# -----------------------------
# 2. English → Russian
# -----------------------------

translator_key = os.getenv("AZURE_TRANSLATOR_KEY")
translator_endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")
translator_region = os.getenv("AZURE_TRANSLATOR_REGION")

url = f"{translator_endpoint}/translate"

params = {
    "api-version": "3.0",
    "from": "en",
    "to": "ru",
}

headers = {
    "Ocp-Apim-Subscription-Key": translator_key,
    "Ocp-Apim-Subscription-Region": translator_region,
    "Content-Type": "application/json",
}

body = [
    {
        "text": english_text
    }
]

translation_start = time.perf_counter()

response = requests.post(
    url,
    params=params,
    headers=headers,
    json=body,
)

translation_end = time.perf_counter()

translation_time = translation_end - translation_start

print(f"Translation time: {translation_time:.2f} seconds")


if response.status_code != 200:
    print("Translation failed:")
    print(response.text)
    exit()


russian_text = response.json()[0]["translations"][0]["text"]

print("Russian:", russian_text)


# -----------------------------
# 3. Russian Text-to-Speech
# -----------------------------

speech_config.speech_synthesis_voice_name = "ru-RU-SvetlanaNeural"

output_config = speechsdk.audio.AudioOutputConfig(
    use_default_speaker=True
)

synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=speech_config,
    audio_config=output_config,
)

print("Speaking Russian...")

tts_start = time.perf_counter()

tts_result = synthesizer.speak_text_async(russian_text).get()

tts_end = time.perf_counter()

tts_time = tts_end - tts_start


if tts_result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:

    print("Russian speech synthesis completed.")

    print(f"TTS time: {tts_time:.2f} seconds")


elif tts_result.reason == speechsdk.ResultReason.Canceled:

    cancellation = tts_result.cancellation_details

    print("Speech synthesis canceled.")
    print("Reason:", cancellation.reason)
    print("Error:", cancellation.error_details)


# -----------------------------
# 4. Total latency
# -----------------------------

total_time = stt_time + translation_time + tts_time

print()
print("-----------------------------")
print(f"STT:          {stt_time:.2f} seconds")
print(f"Translation:  {translation_time:.2f} seconds")
print(f"TTS:          {tts_time:.2f} seconds")
print(f"Total:        {total_time:.2f} seconds")
print("-----------------------------")

#python test_pipeline.py