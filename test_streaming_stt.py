import os
import time

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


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


start_time = time.perf_counter()


def on_recognizing(event):

    elapsed = time.perf_counter() - start_time

    print(
        f"\rPartial [{elapsed:.2f}s]: {event.result.text}",
        end="",
        flush=True
    )


def on_recognized(event):

    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:

        elapsed = time.perf_counter() - start_time

        print()
        print(
            f"FINAL [{elapsed:.2f}s]: "
            f"{event.result.text}"
        )


recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)


print("--------------------------------")
print("SEAMLESS STREAMING STT TEST")
print("--------------------------------")
print()
print("Speak naturally.")
print("Pause whenever you want.")
print("Press ENTER to stop the test.")
print()


recognizer.start_continuous_recognition_async().get()


input()


recognizer.stop_continuous_recognition_async().get()


print()
print("Streaming STT test finished.")