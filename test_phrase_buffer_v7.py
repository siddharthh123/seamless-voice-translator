import os
import threading
import time
from collections import deque

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


HISTORY_SIZE = 3
SAFETY_MARGIN = 2

PAUSE_THRESHOLD = 0.8

last_partial_time = None
pause_reported = False


committed_words = []
phrase_buffer = []


partial_history = deque(
    maxlen=HISTORY_SIZE
)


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

    global committed_words
    global phrase_buffer
    global last_partial_time
    global pause_reported

    text = event.result.text.strip()

    if not text:
        return

    last_partial_time = time.perf_counter()
    pause_reported = False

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

    committed_count = len(
        committed_words
    )

    safe_count = max(
        0,
        len(stable_words) - SAFETY_MARGIN
    )

    if safe_count <= committed_count:
        return

    new_safe_words = stable_words[
        committed_count:safe_count
    ]

    if not new_safe_words:
        return

    committed_words = stable_words[
        :safe_count
    ]

    phrase_buffer.extend(
        new_safe_words
    )

    print()
    print(
        "NEW SAFE:",
        " ".join(new_safe_words)
    )

    print(
        "PHRASE BUFFER:",
        " ".join(phrase_buffer)
    )


def on_recognized(event):

    global partial_history
    global committed_words
    global phrase_buffer
    global last_partial_time
    global pause_reported

    if event.result.reason != speechsdk.ResultReason.RecognizedSpeech:
        return

    final_text = event.result.text.strip()

    if not final_text:
        return

    print()
    print("FINAL:", final_text)

    print(
        "PHRASE READY:",
        final_text
    )

    partial_history.clear()
    committed_words.clear()
    phrase_buffer.clear()

    last_partial_time = None
    pause_reported = False

    print("BUFFER RESET")


def pause_monitor():

    global pause_reported

    while True:

        if last_partial_time is None:

            time.sleep(0.05)

            continue

        silence_time = (
            time.perf_counter()
            - last_partial_time
        )

        if (
            silence_time >= PAUSE_THRESHOLD
            and not pause_reported
        ):

            print()
            print(
                "⏸️ NATURAL PAUSE DETECTED"
            )

            pause_reported = True

        time.sleep(0.05)


recognizer.recognizing.connect(
    on_recognizing
)

recognizer.recognized.connect(
    on_recognized
)


pause_thread = threading.Thread(
    target=pause_monitor,
    daemon=True
)

pause_thread.start()


print("--------------------------------")
print("SEAMLESS PHRASE BUFFER V7")
print("--------------------------------")
print()
print("Speak naturally.")
print()
print(
    "Testing natural pause detection."
)
print()
print("Press ENTER to stop.")
print()


recognizer.start_continuous_recognition_async().get()


input()


recognizer.stop_continuous_recognition_async().get()


print()
print("--------------------------------")
print("TEST FINISHED")
print("--------------------------------")