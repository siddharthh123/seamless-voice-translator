import os
import time

import azure.cognitiveservices.speech as speechsdk
import requests
from dotenv import load_dotenv


load_dotenv()


# -----------------------------
# SETTINGS
# -----------------------------

SPEECH_LANGUAGE = "en-US"

TRANSLATION_FROM = "en"
TRANSLATION_TO = "ru"

SILENCE_DURATION = 0.7


# -----------------------------
# TIMING
# -----------------------------

program_start = time.perf_counter()


def elapsed_time():

    return time.perf_counter() - program_start


# -----------------------------
# AZURE SPEECH
# -----------------------------

speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

speech_config.speech_recognition_language = (
    SPEECH_LANGUAGE
)


audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)


recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config
)


# -----------------------------
# AZURE TRANSLATOR
# -----------------------------

translator_key = os.getenv(
    "AZURE_TRANSLATOR_KEY"
)

translator_endpoint = os.getenv(
    "AZURE_TRANSLATOR_ENDPOINT"
)

translator_region = os.getenv(
    "AZURE_TRANSLATOR_REGION"
)


def translate_text(text):

    url = (
        f"{translator_endpoint}/translate"
    )

    params = {
        "api-version": "3.0",
        "from": TRANSLATION_FROM,
        "to": TRANSLATION_TO,
    }

    headers = {
        "Ocp-Apim-Subscription-Key":
            translator_key,
        "Ocp-Apim-Subscription-Region":
            translator_region,
        "Content-Type": "application/json",
    }

    body = [
        {
            "text": text
        }
    ]

    start_time = time.perf_counter()

    response = requests.post(
        url,
        params=params,
        headers=headers,
        json=body,
        timeout=10,
    )

    translation_time = (
        time.perf_counter()
        - start_time
    )

    response.raise_for_status()

    result = response.json()

    translated_text = (
        result[0]["translations"][0]["text"]
    )

    return (
        translated_text,
        translation_time,
    )


# -----------------------------
# AZURE FINAL RESULT
# -----------------------------

def on_recognized(event):

    if (
        event.result.reason
        != speechsdk.ResultReason.RecognizedSpeech
    ):
        return

    final_text = event.result.text.strip()

    if not final_text:
        return

    print()
    print(
        f"[{elapsed_time():.2f}s] "
        "AZURE FINAL:"
    )

    print(final_text)

    try:

        translated_text, translation_time = (
            translate_text(final_text)
        )

        print()
        print(
            f"[{elapsed_time():.2f}s] "
            "RUSSIAN TRANSLATION:"
        )

        print(translated_text)

        print()
        print(
            "Translation latency:"
            f" {translation_time:.3f}s"
        )

    except Exception as error:

        print()
        print("TRANSLATION ERROR:")
        print(error)


# -----------------------------
# AZURE PARTIAL RESULT
# -----------------------------

def on_recognizing(event):

    text = event.result.text.strip()

    if not text:
        return

    print()
    print(
        f"[{elapsed_time():.2f}s] "
        "AZURE PARTIAL:"
    )

    print(text)


# -----------------------------
# CONNECT EVENTS
# -----------------------------

recognizer.recognizing.connect(
    on_recognizing
)

recognizer.recognized.connect(
    on_recognized
)


# -----------------------------
# START
# -----------------------------

print("--------------------------------")
print("SEAMLESS V10")
print("--------------------------------")
print()
print(
    "Azure Streaming STT → Translator"
)
print()
print(
    f"Silence setting: "
    f"{SILENCE_DURATION}s"
)
print()
print("Speak naturally.")
print()
print("Press ENTER to stop.")
print()


recognizer.start_continuous_recognition_async().get()


input()


recognizer.stop_continuous_recognition_async().get()


print()
print("--------------------------------")
print("V10 TEST FINISHED")
print("--------------------------------")