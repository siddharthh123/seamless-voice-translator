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
emitted_word_count = 0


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
    global emitted_word_count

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

        stable_text = " ".join(stable_words)

        print(
            "Stable prefix:",
            stable_text
        )

        if len(stable_words) > emitted_word_count:

            new_words = stable_words[emitted_word_count:]

            new_chunk = " ".join(new_words)

            print(
                "NEW CHUNK:",
                new_chunk
            )

            emitted_word_count = len(stable_words)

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
print("SEAMLESS CHUNK DETECTOR TEST")
print("--------------------------------")
print()
print("Speak naturally.")
print("Press ENTER when finished.")
print()


recognizer.start_continuous_recognition_async().get()

input()

recognizer.stop_continuous_recognition_async().get()


print()
print("Chunk detector test finished.")