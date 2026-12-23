import os
import time

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


# --------------------------------
# Configuration
# --------------------------------

STABILITY_TIME = 0.8


# --------------------------------
# Azure Speech
# --------------------------------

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


# --------------------------------
# Chunk state
# --------------------------------

last_partial = ""
last_change_time = None

last_emitted_text = ""


def on_recognizing(event):

    global last_partial
    global last_change_time

    text = event.result.text.strip()

    if not text:
        return

    current_time = time.perf_counter()

    # The partial transcript changed.
    if text != last_partial:

        last_partial = text
        last_change_time = current_time

        print()
        print("Partial:", text)

        return

    # The partial transcript has remained unchanged.
    if last_change_time is not None:

        stable_for = current_time - last_change_time

        if stable_for >= STABILITY_TIME:

            print()
            print(
                f"Stable for {stable_for:.2f}s:",
                text
            )

            # Reset so we don't emit the same chunk repeatedly.
            last_change_time = None


def on_recognized(event):

    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:

        print()
        print("FINAL:", event.result.text)


recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)


# --------------------------------
# Start
# --------------------------------

print("--------------------------------")
print("SEAMLESS STABLE CHUNK TEST")
print("--------------------------------")
print()
print("Speak naturally.")
print("Press ENTER when finished.")
print()


recognizer.start_continuous_recognition_async().get()


input()


recognizer.stop_continuous_recognition_async().get()


print()
print("Stable chunk test finished.")