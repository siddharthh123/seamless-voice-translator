import time

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

SILENCE_THRESHOLD = 0.01
SILENCE_DURATION = 1.0


speech_started = False
speech_start_time = None
last_speech_time = None
speech_ended = False


def audio_callback(indata, frames, time_info, status):
    global speech_started
    global speech_start_time
    global last_speech_time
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

        last_speech_time = current_time

    elif speech_started and last_speech_time is not None:

        silence_time = current_time - last_speech_time

        if silence_time >= SILENCE_DURATION:

            speech_ended = True

            print()
            print("🤫 End of speech detected")


print("--------------------------------")
print("SEAMLESS VAD TEST")
print("--------------------------------")
print()
print("Say one sentence.")
print("Then stop speaking.")
print()
print("Listening...")


with sd.InputStream(
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    channels=1,
    dtype="float32",
    callback=audio_callback,
):

    while not speech_ended:
        time.sleep(0.05)


print()
print("--------------------------------")
print("VAD RESULT")
print("--------------------------------")

if speech_start_time is not None and last_speech_time is not None:

    speech_duration = last_speech_time - speech_start_time

    print(f"Speech duration: {speech_duration:.2f} seconds")
    print(f"Silence required: {SILENCE_DURATION:.2f} seconds")

else:

    print("No speech was detected.")