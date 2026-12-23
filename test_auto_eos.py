import os
import time
import threading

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

recognized_event = threading.Event()

recognized_text = None
recognized_time = None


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


recognizer.recognized.connect(on_recognized)

print("--------------------------------")
print("AUTOMATIC END-OF-SPEECH TEST")
print("--------------------------------")
print()
print("Speak one sentence in English.")
print("Do NOT press ENTER.")
print("Just stop speaking when you finish.")
print()

start_time = time.perf_counter()

recognizer.start_continuous_recognition_async().get()

recognized_event.wait()

recognizer.stop_continuous_recognition_async().get()

print()
print("--------------------------------")
print("RESULT")
print("--------------------------------")

if recognized_time is not None:
    print(
        f"Time until Azure final recognition: "
        f"{recognized_time - start_time:.3f} seconds"
    )

print()
print("Automatic end-of-speech detection worked.")