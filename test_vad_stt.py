import os
import time
import threading

import numpy as np
import sounddevice as sd
import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


# --------------------------------
# VAD configuration
# --------------------------------

SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

SILENCE_THRESHOLD = 0.01
SILENCE_DURATION = 1.0


# --------------------------------
# VAD state
# --------------------------------

speech_started = False
speech_start_time = None
vad_end_time = None
speech_ended = False


def audio_callback(indata, frames, time_info, status):
    global speech_started
    global speech_start_time
    global vad_end_time
    global speech_ended

    if status:
        print(status)

    audio = indata[:, 0]

    volume = np.sqrt(np.mean(audio ** 2))

    current_time = time.perf_counter()

    if volume > SILENCE_THRESHOLD:

        if not speech_started:
            speech_started = True
            speech_start_time = current_time

            print()
            print("🗣️ Speech detected")

        # Keep updating while speech continues.
        vad_end_time = None

    elif speech_started:

        # We only start counting silence after speech begins.
        if vad_end_time is None:
            vad_end_time = current_time

        silence_time = current_time - vad_end_time

        if silence_time >= SILENCE_DURATION:

            speech_ended = True

            print()
            print("🤫 VAD detected end of speech")


# --------------------------------
# Azure Speech configuration
# --------------------------------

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


# --------------------------------
# Azure recognition state
# --------------------------------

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
        print("📝 Azure final recognition:")
        print(recognized_text)

        recognized_event.set()


recognizer.recognized.connect(on_recognized)


# --------------------------------
# Start test
# --------------------------------

print("--------------------------------")
print("VAD → AZURE STT LATENCY TEST")
print("--------------------------------")
print()
print("Speak one sentence.")
print("Then stop speaking.")
print()
print("Listening...")


recognizer.start_continuous_recognition_async().get()


with sd.InputStream(
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    channels=1,
    dtype="float32",
    callback=audio_callback,
):

    while not speech_ended:
        time.sleep(0.05)


# --------------------------------
# Wait for Azure final result
# --------------------------------

recognized_event.wait(timeout=10)


recognizer.stop_continuous_recognition_async().get()


# --------------------------------
# Results
# --------------------------------

print()
print("--------------------------------")
print("RESULT")
print("--------------------------------")

if vad_end_time is not None and recognized_time is not None:

    latency = recognized_time - vad_end_time

    print(f"VAD end-of-speech → Azure final: {latency:.3f} seconds")

elif recognized_time is None:

    print("Azure did not produce a final recognition result.")

else:

    print("Could not calculate latency.")


print()
print("VAD silence duration:", SILENCE_DURATION, "seconds")