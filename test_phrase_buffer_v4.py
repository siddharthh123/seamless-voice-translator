import time

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1

VAD_THRESHOLD = 0.01
SILENCE_DURATION = 0.8


speech_detected = False
last_speech_time = None


def detect_speech_pause():

    global speech_detected
    global last_speech_time

    block_size = int(
        SAMPLE_RATE * BLOCK_DURATION
    )

    print()
    print("VAD listening...")
    print("Start speaking.")

    def callback(indata, frames, time_info, status):

        global speech_detected
        global last_speech_time

        audio = indata[:, 0]

        rms = np.sqrt(
            np.mean(audio ** 2)
        )

        if rms > VAD_THRESHOLD:

            if not speech_detected:

                print("🗣️ Speech detected")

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

                print("🤫 Speech pause detected")

                speech_detected = False
                last_speech_time = None

                return


print("--------------------------------")
print("SEAMLESS VAD PAUSE TEST")
print("--------------------------------")
print()
print("Speak normally.")
print("Pause for about 0.8 seconds.")
print("Press Ctrl+C to stop.")
print()

detect_speech_pause()