import os
import threading
import time

import azure.cognitiveservices.speech as speechsdk
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv


load_dotenv()


# -----------------------------
# VAD SETTINGS
# -----------------------------

SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1

VAD_THRESHOLD = 0.01
SILENCE_DURATION = 0.7


# -----------------------------
# SHARED STATE
# -----------------------------

program_start = time.perf_counter()

speech_detected = False
last_speech_time = None

vad_speech_start_time = None
vad_pause_time = None

state_lock = threading.Lock()


# -----------------------------
# AZURE SPEECH
# -----------------------------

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


# -----------------------------
# TIME HELPER
# -----------------------------

def elapsed_time():

    return time.perf_counter() - program_start


# -----------------------------
# VAD CALLBACK
# -----------------------------

def vad_callback(
    indata,
    frames,
    time_info,
    status
):

    global speech_detected
    global last_speech_time
    global vad_speech_start_time

    audio = indata[:, 0]

    rms = np.sqrt(
        np.mean(audio ** 2)
    )

    current_time = time.perf_counter()

    if rms > VAD_THRESHOLD:

        if not speech_detected:

            speech_detected = True

            vad_speech_start_time = (
                current_time
            )

            print()
            print(
                f"[{elapsed_time():.2f}s] "
                "VAD: SPEECH START"
            )

        last_speech_time = current_time


# -----------------------------
# VAD MONITOR
# -----------------------------

def vad_monitor():

    global speech_detected
    global last_speech_time
    global vad_pause_time

    block_size = int(
        SAMPLE_RATE * BLOCK_DURATION
    )

    print()
    print("VAD worker started.")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=block_size,
        callback=vad_callback
    ):

        while True:

            time.sleep(0.05)

            if not speech_detected:
                continue

            if last_speech_time is None:
                continue

            silence_time = (
                time.perf_counter()
                - last_speech_time
            )

            if silence_time >= SILENCE_DURATION:

                vad_pause_time = (
                    time.perf_counter()
                )

                print()
                print(
                    f"[{elapsed_time():.2f}s] "
                    "VAD: PAUSE CONFIRMED"
                )

                speech_detected = False
                last_speech_time = None


# -----------------------------
# AZURE PARTIAL RESULT
# -----------------------------

def on_recognizing(event):

    text = event.result.text.strip()

    if not text:
        return

    print()
    print(
        f"[{elapsed_time():.2f}s] "
        "AZURE PARTIAL:"
    )

    print(text)


# -----------------------------
# AZURE FINAL RESULT
# -----------------------------

def on_recognized(event):

    if (
        event.result.reason
        != speechsdk.ResultReason.RecognizedSpeech
    ):
        return

    final_text = event.result.text.strip()

    if not final_text:
        return

    print()
    print(
        f"[{elapsed_time():.2f}s] "
        "AZURE FINAL:"
    )

    print(final_text)

    if vad_pause_time is not None:

        difference = (
            time.perf_counter()
            - vad_pause_time
        )

        print()
        print(
            "VAD pause → Azure FINAL:"
            f" {difference:.3f}s"
        )


# -----------------------------
# CONNECT AZURE EVENTS
# -----------------------------

recognizer.recognizing.connect(
    on_recognizing
)

recognizer.recognized.connect(
    on_recognized
)


# -----------------------------
# START VAD
# -----------------------------

vad_thread = threading.Thread(
    target=vad_monitor,
    daemon=True
)

vad_thread.start()


# -----------------------------
# START TEST
# -----------------------------

print("--------------------------------")
print("SEAMLESS V8")
print("--------------------------------")
print()
print("VAD + Azure timing experiment")
print()
print("Speak naturally.")
print()
print("Make a few deliberate pauses.")
print()
print("Press ENTER to stop.")
print()


recognizer.start_continuous_recognition_async().get()


input()


recognizer.stop_continuous_recognition_async().get()


print()
print("--------------------------------")
print("V8 TEST FINISHED")
print("--------------------------------")