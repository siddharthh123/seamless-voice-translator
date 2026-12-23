import os
import time
import threading

import numpy as np
import sounddevice as sd
import requests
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
last_speech_time = None
speech_ended = False
vad_end_time = None


def audio_callback(indata, frames, time_info, status):
    global speech_started
    global speech_start_time
    global last_speech_time
    global speech_ended
    global vad_end_time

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

        if silence_time >= SILENCE_DURATION and not speech_ended:

            speech_ended = True
            vad_end_time = current_time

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
# Azure STT state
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
        print("📝 Final English:")
        print(recognized_text)

        recognized_event.set()


recognizer.recognized.connect(on_recognized)


# --------------------------------
# Start VAD + Azure STT
# --------------------------------

print("--------------------------------")
print("SEAMLESS AUTOMATIC E2E TEST")
print("--------------------------------")
print()
print("Speak one sentence in English.")
print("Do NOT press ENTER.")
print("Stop speaking when you finish.")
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
# Wait for Azure final recognition
# --------------------------------

recognized_event.wait(timeout=10)

recognizer.stop_continuous_recognition_async().get()


if recognized_text is None:

    print()
    print("Azure did not produce a final transcript.")

    exit()


# --------------------------------
# STT latency
# --------------------------------

stt_latency = recognized_time - vad_end_time


# --------------------------------
# Azure Translator
# --------------------------------

translator_key = os.getenv("AZURE_TRANSLATOR_KEY")
translator_endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")
translator_region = os.getenv("AZURE_TRANSLATOR_REGION")

url = f"{translator_endpoint}/translate"

params = {
    "api-version": "3.0",
    "from": "en",
    "to": "ru",
}

headers = {
    "Ocp-Apim-Subscription-Key": translator_key,
    "Ocp-Apim-Subscription-Region": translator_region,
    "Content-Type": "application/json",
}

body = [
    {
        "text": recognized_text
    }
]


translation_start = time.perf_counter()

response = requests.post(
    url,
    params=params,
    headers=headers,
    json=body,
)

translation_end = time.perf_counter()


if response.status_code != 200:

    print()
    print("Translation failed.")
    print(response.text)

    exit()


russian_text = response.json()[0]["translations"][0]["text"]

translation_time = translation_end - translation_start


# --------------------------------
# Azure Text-to-Speech
# --------------------------------

speech_config.speech_synthesis_voice_name = "ru-RU-SvetlanaNeural"

output_config = speechsdk.audio.AudioOutputConfig(
    use_default_speaker=True
)

synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=speech_config,
    audio_config=output_config
)


first_audio_time = None


def on_synthesizing(event):

    global first_audio_time

    if first_audio_time is None:

        first_audio_time = time.perf_counter()


synthesizer.synthesizing.connect(on_synthesizing)


tts_start = time.perf_counter()

result = synthesizer.speak_text_async(russian_text).get()

tts_end = time.perf_counter()


# --------------------------------
# Results
# --------------------------------

if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:

    print()
    print("🇬🇧 English:")
    print(recognized_text)

    print()
    print("🇷🇺 Russian:")
    print(russian_text)

    print()
    print("--------------------------------")
    print("SEAMLESS E2E LATENCY")
    print("--------------------------------")

    print(f"VAD silence window: {SILENCE_DURATION:.3f} seconds")

    print(f"VAD → Azure final STT: {stt_latency:.3f} seconds")

    print(f"Translation: {translation_time:.3f} seconds")

    if first_audio_time is not None:

        tts_first_audio = first_audio_time - tts_start

        end_to_audio = first_audio_time - vad_end_time

        print(f"TTS time to first audio: {tts_first_audio:.3f} seconds")

        print(
            f"VAD end-of-speech → first Russian audio: "
            f"{end_to_audio:.3f} seconds"
        )

    print(
        f"Total TTS/playback time: "
        f"{tts_end - tts_start:.3f} seconds"
    )


elif result.reason == speechsdk.ResultReason.Canceled:

    cancellation = result.cancellation_details

    print()
    print("Speech synthesis canceled.")
    print("Reason:", cancellation.reason)
    print("Error:", cancellation.error_details)