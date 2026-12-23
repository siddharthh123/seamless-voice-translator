import os
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


HISTORY_SIZE = 3
SAFETY_MARGIN = 2

SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1

VAD_THRESHOLD = 0.01
SILENCE_DURATION = 0.8


speech_detected = False
last_speech_time = None

pause_detected = False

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


def vad_worker():

    global speech_detected
    global last_speech_time
    global pause_detected

    block_size = int(
        SAMPLE_RATE * BLOCK_DURATION
    )

    print()
    print("VAD worker started.")

    def callback(indata, frames, time_info, status):

        global speech_detected
        global last_speech_time

        audio = indata[:, 0]

        rms = np.sqrt(
            np.mean(audio ** 2)
        )

        if rms > VAD_THRESHOLD:

            speech_detected = True
            last_speech_time = time.perf_counter()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=block_size,
        callback=callback
    ):

        while True:

            time.sleep(0.1)

            if not speech_detected:
                continue

            if last_speech_time is None:
                continue

            silence_time = (
                time.perf_counter()
                - last_speech_time
            )

            if silence_time >= SILENCE_DURATION:

                print()
                print("🤫 VAD PAUSE DETECTED")

                pause_detected = True

                speech_detected = False
                last_speech_time = None

                return


def on_recognizing(event):

    global committed_words
    global phrase_buffer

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

    if (
        event.result.reason
        == speechsdk.ResultReason.RecognizedSpeech
    ):

        text = event.result.text.strip()

        if text:

            print()
            print("FINAL:")
            print(text)


recognizer.recognizing.connect(
    on_recognizing
)

recognizer.recognized.connect(
    on_recognized
)


print("--------------------------------")
print("SEAMLESS PHRASE BUFFER V5")
print("--------------------------------")
print()
print("Speak naturally.")
print()
print("The VAD will detect a pause.")
print("The phrase buffer will then be shown.")
print()
print("Press ENTER to stop.")
print()


vad_thread = threading.Thread(
    target=vad_worker,
    daemon=True
)

vad_thread.start()


recognizer.start_continuous_recognition_async().get()


input()


recognizer.stop_continuous_recognition_async().get()


print()

if phrase_buffer:

    print(
        "FINAL PHRASE BUFFER:",
        " ".join(phrase_buffer)
    )

else:

    print(
        "FINAL PHRASE BUFFER: empty"
    )


print()
print("--------------------------------")
print("TEST FINISHED")
print("--------------------------------")