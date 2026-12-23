import os
import time

import azure.cognitiveservices.speech as speechsdk
import requests
from dotenv import load_dotenv


load_dotenv()


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

SPEECH_LANGUAGE = "ru-RU"

TRANSLATION_FROM = "ru"
TRANSLATION_TO = "en"

TTS_LANGUAGE = "en-US"
TTS_VOICE = "en-US-JennyNeural"


# ---------------------------------------------------------
# Azure Speech configuration
# ---------------------------------------------------------

speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

speech_config.speech_recognition_language = SPEECH_LANGUAGE


audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)


recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config
)


# ---------------------------------------------------------
# Azure Translator configuration
# ---------------------------------------------------------

translator_key = os.getenv("AZURE_TRANSLATOR_KEY")
translator_endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")
translator_region = os.getenv("AZURE_TRANSLATOR_REGION")


def translate_text(text):

    url = f"{translator_endpoint}/translate"

    params = {
        "api-version": "3.0",
        "from": TRANSLATION_FROM,
        "to": TRANSLATION_TO,
    }

    headers = {
        "Ocp-Apim-Subscription-Key": translator_key,
        "Ocp-Apim-Subscription-Region": translator_region,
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
        time.perf_counter() - start_time
    )

    response.raise_for_status()

    result = response.json()

    translated_text = (
        result[0]["translations"][0]["text"]
    )

    return translated_text, translation_time


# ---------------------------------------------------------
# Azure Text-to-Speech configuration
# ---------------------------------------------------------

tts_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

tts_config.speech_synthesis_language = TTS_LANGUAGE
tts_config.speech_synthesis_voice_name = TTS_VOICE


tts_synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=tts_config
)


# ---------------------------------------------------------
# TTS timing
# ---------------------------------------------------------

tts_start_time = None
tts_first_audio_time = None


def on_tts_audio(event):

    global tts_first_audio_time

    if tts_first_audio_time is None:

        tts_first_audio_time = (
            time.perf_counter()
        )

        ttfa = (
            tts_first_audio_time
            - tts_start_time
        )

        print()
        print(
            "TTS time to first audio:"
            f" {ttfa:.3f}s"
        )


tts_synthesizer.synthesizing.connect(
    on_tts_audio
)


# ---------------------------------------------------------
# Russian speech recognition
# ---------------------------------------------------------

def on_recognized(event):

    global tts_start_time
    global tts_first_audio_time

    if (
        event.result.reason
        != speechsdk.ResultReason.RecognizedSpeech
    ):
        return


    russian_text = event.result.text.strip()


    if not russian_text:
        return


    print()
    print("--------------------------------")
    print("RUSSIAN FINAL")
    print("--------------------------------")

    print(russian_text)


    # -----------------------------------------------------
    # Translation
    # -----------------------------------------------------

    try:

        english_text, translation_time = (
            translate_text(russian_text)
        )


        print()
        print("ENGLISH TRANSLATION")

        print(english_text)

        print()

        print(
            "Translation latency:"
            f" {translation_time:.3f}s"
        )


    except Exception as error:

        print()
        print("TRANSLATION ERROR:")
        print(error)

        return


    # -----------------------------------------------------
    # English TTS
    # -----------------------------------------------------

    print()
    print("--------------------------------")
    print("STARTING ENGLISH TTS")
    print("--------------------------------")


    tts_start_time = time.perf_counter()
    tts_first_audio_time = None


    result = tts_synthesizer.speak_text_async(
        english_text
    ).get()


    if (
        result.reason
        == speechsdk.ResultReason.SynthesizingAudioCompleted
    ):

        total_tts_time = (
            time.perf_counter()
            - tts_start_time
        )

        print()
        print("TTS completed.")

        print(
            "Total TTS time:"
            f" {total_tts_time:.3f}s"
        )


    elif (
        result.reason
        == speechsdk.ResultReason.Canceled
    ):

        cancellation = (
            speechsdk.SpeechSynthesisCancellationDetails(
                result
            )
        )

        print()
        print("TTS CANCELED")

        print(
            "Reason:",
            cancellation.reason
        )


# ---------------------------------------------------------
# Russian partial speech recognition
# ---------------------------------------------------------

def on_recognizing(event):

    russian_text = event.result.text.strip()


    if not russian_text:
        return


    print()
    print("RUSSIAN PARTIAL:")

    print(russian_text)


# ---------------------------------------------------------
# Connect Azure events
# ---------------------------------------------------------

recognizer.recognizing.connect(
    on_recognizing
)


recognizer.recognized.connect(
    on_recognized
)


# ---------------------------------------------------------
# Start
# ---------------------------------------------------------

print("--------------------------------")
print("SEAMLESS RU → EN V1")
print("--------------------------------")
print()

print(
    "Russian Streaming STT"
    " → Translator"
    " → English TTS"
)

print()

print("Speak naturally in Russian.")

print()

print("Press ENTER to stop.")

print()


recognizer.start_continuous_recognition_async().get()


input()


# ---------------------------------------------------------
# Stop recognition
# ---------------------------------------------------------

recognizer.stop_continuous_recognition_async().get()


print()
print("--------------------------------")
print("RU → EN V1 TEST FINISHED")
print("--------------------------------")