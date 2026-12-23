import os
import time
import threading

import requests
import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv

load_dotenv()

# Azure Speech configuration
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
    audio_config=audio_config
)

# Recognition state
recognized_event = threading.Event()

recognized_text = None
recognized_time = None
speech_end_time = None


def on_speech_end(event):
    global speech_end_time

    speech_end_time = time.perf_counter()

    print()
    print("Azure detected end of speech.")


def on_recognized(event):
    global recognized_text
    global recognized_time

    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:
        recognized_text = event.result.text
        recognized_time = time.perf_counter()

        print()
        print("Final English:")
        print(recognized_text)

        recognized_event.set()


recognizer.speech_end_detected.connect(on_speech_end)
recognizer.recognized.connect(on_recognized)

print("--------------------------------")
print("SEAMLESS AUTOMATIC E2E TEST")
print("--------------------------------")
print()
print("Speak one sentence in English.")
print("Do NOT press ENTER.")
print("Just stop speaking when you finish.")
print()

recognizer.start_continuous_recognition_async().get()

# Wait until Azure produces the final transcription.
recognized_event.wait()

recognizer.stop_continuous_recognition_async().get()


# Check that Azure detected the speech ending.
if speech_end_time is None:
    print()
    print("Azure did not report speech_end_detected.")
    exit()

if recognized_time is None:
    print()
    print("Azure did not produce final recognition.")
    exit()


# STT finalization latency
stt_finalization_time = recognized_time - speech_end_time


# Azure Translator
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
        "text": recognized_text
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


if response.status_code != 200:
    print()
    print("Translation failed.")
    print(response.text)
    exit()


russian_text = response.json()[0]["translations"][0]["text"]

translation_time = translation_end - translation_start


# Azure Text-to-Speech
speech_config.speech_synthesis_voice_name = "ru-RU-SvetlanaNeural"

output_config = speechsdk.audio.AudioOutputConfig(
    use_default_speaker=True
)

synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=speech_config,
    audio_config=output_config
)


first_audio_time = None


def on_synthesizing(event):
    global first_audio_time

    if first_audio_time is None:
        first_audio_time = time.perf_counter()


synthesizer.synthesizing.connect(on_synthesizing)


tts_start = time.perf_counter()

result = synthesizer.speak_text_async(russian_text).get()

tts_end = time.perf_counter()


if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:

    print()
    print("Russian:")
    print(russian_text)

    print()
    print("--------------------------------")
    print("SEAMLESS E2E LATENCY")
    print("--------------------------------")

    print(
        f"STT finalization: "
        f"{stt_finalization_time:.3f} seconds"
    )

    print(
        f"Translation: "
        f"{translation_time:.3f} seconds"
    )

    if first_audio_time is not None:

        tts_first_audio = first_audio_time - tts_start

        end_of_speech_to_audio = (
            first_audio_time - speech_end_time
        )

        print(
            f"TTS time to first audio: "
            f"{tts_first_audio:.3f} seconds"
        )

        print(
            f"SPEECH END → FIRST RUSSIAN AUDIO: "
            f"{end_of_speech_to_audio:.3f} seconds"
        )

    print(
        f"Total TTS/playback time: "
        f"{tts_end - tts_start:.3f} seconds"
    )


elif result.reason == speechsdk.ResultReason.Canceled:

    cancellation = result.cancellation_details

    print()
    print("Speech synthesis canceled.")
    print("Reason:", cancellation.reason)
    print("Error:", cancellation.error_details)