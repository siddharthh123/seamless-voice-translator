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

        print("\nFinal recognition:")
        print(recognized_text)

        recognized_event.set()


recognizer.recognized.connect(on_recognized)


print("Speak one sentence in English.")
print("Immediately press ENTER after you finish speaking.")
print()


recognizer.start_continuous_recognition_async().get()


input("Press ENTER immediately after finishing your sentence...")


enter_time = time.perf_counter()


recognized_event.wait()


recognizer.stop_continuous_recognition_async().get()


end_of_speech_to_final = recognized_time - enter_time


print()
print("--------------------------------")
print("STT end-of-speech measurement")
print("--------------------------------")

print(
    f"ENTER → final recognition: "
    f"{end_of_speech_to_final:.3f} seconds"
)

print()
print("This is an approximation because")
print("your ENTER reaction time is included.")