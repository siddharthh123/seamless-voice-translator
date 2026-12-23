import os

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


previous_words = []


def find_stable_prefix(previous, current):

    stable_words = []

    for old_word, new_word in zip(previous, current):

        if old_word.lower() == new_word.lower():
            stable_words.append(new_word)
        else:
            break

    return stable_words


def on_recognizing(event):

    global previous_words

    text = event.result.text.strip()

    if not text:
        return

    current_words = text.split()

    stable_words = find_stable_prefix(
        previous_words,
        current_words
    )

    print()
    print("Partial:", text)

    if stable_words:

        print(
            "Stable prefix:",
            " ".join(stable_words)
        )

    previous_words = current_words


def on_recognized(event):

    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:

        text = event.result.text.strip()

        if text:
            print()
            print("FINAL:", text)


recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)


print("--------------------------------")
print("SEAMLESS STABLE PREFIX TEST")
print("--------------------------------")
print()
print("Speak naturally.")
print("Press ENTER when finished.")
print()


recognizer.start_continuous_recognition_async().get()

input()

recognizer.stop_continuous_recognition_async().get()


print()
print("Stable prefix test finished.")