import os
from collections import deque

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


HISTORY_SIZE = 3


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


partial_history = deque(maxlen=HISTORY_SIZE)

committed_word_count = 0


def common_prefix(word_lists):

    if not word_lists:
        return []

    result = []

    for position in range(len(word_lists[0])):

        word = word_lists[0][position]

        if all(
            len(words) > position
            and words[position].lower() == word.lower()
            for words in word_lists[1:]
        ):
            result.append(word)

        else:
            break

    return result


def on_recognizing(event):

    global committed_word_count

    text = event.result.text.strip()

    if not text:
        return

    current_words = text.split()

    partial_history.append(current_words)

    print()
    print("PARTIAL:")
    print(text)

    if len(partial_history) < HISTORY_SIZE:
        print(
            f"Waiting for {HISTORY_SIZE} partials..."
        )
        return

    stable_words = common_prefix(
        list(partial_history)
    )

    stable_count = len(stable_words)

    if stable_count > committed_word_count:

        new_stable_words = stable_words[
            committed_word_count:
        ]

        print()
        print(
            "STABLE:",
            " ".join(new_stable_words)
        )

        committed_word_count = stable_count


def on_recognized(event):

    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:

        text = event.result.text.strip()

        if text:

            print()
            print("FINAL:")
            print(text)


recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)


print("--------------------------------")
print("SEAMLESS 3-PARTIAL STABILITY TEST")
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