import os

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


MIN_PHRASE_WORDS = 4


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

committed_words = []

phrase_buffer = []


def common_prefix(previous, current):

    result = []

    for old, new in zip(previous, current):

        if old.lower() == new.lower():
            result.append(new)

        else:
            break

    return result


def on_recognizing(event):

    global previous_words
    global committed_words
    global phrase_buffer

    text = event.result.text.strip()

    if not text:
        return

    current_words = text.split()

    stable_prefix = common_prefix(
        previous_words,
        current_words
    )

    print()
    print("PARTIAL:")
    print(text)

    if stable_prefix:

        stable_count = len(stable_prefix)

        committed_count = len(committed_words)

        if stable_count > committed_count:

            new_stable_words = stable_prefix[committed_count:]

            if new_stable_words:

                phrase_buffer.extend(new_stable_words)

                committed_words = stable_prefix.copy()

                print()
                print(
                    "STABLE WORDS:",
                    " ".join(new_stable_words)
                )

                print(
                    "PHRASE BUFFER:",
                    " ".join(phrase_buffer)
                )

                if len(phrase_buffer) >= MIN_PHRASE_WORDS:

                    print()
                    print(
                        ">>> PHRASE READY:",
                        " ".join(phrase_buffer)
                    )

                    phrase_buffer.clear()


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
print("SEAMLESS PHRASE BUFFER TEST")
print("--------------------------------")
print()
print("Speak naturally.")
print("Press ENTER when finished.")
print()


recognizer.start_continuous_recognition_async().get()

input()

recognizer.stop_continuous_recognition_async().get()


print()
print("--------------------------------")
print("TEST FINISHED")
print("--------------------------------")