import os
import queue
import threading
import time

import azure.cognitiveservices.speech as speechsdk
import requests
from dotenv import load_dotenv


load_dotenv()


# ---------------------------------------------------------
# TTS queue
# ---------------------------------------------------------

tts_queue = queue.Queue()


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

SPEECH_LANGUAGE = "en-US"

TRANSLATION_FROM = "en"
TRANSLATION_TO = "ru"

TTS_LANGUAGE = "ru-RU"
TTS_VOICE = "ru-RU-SvetlanaNeural"


program_start = time.perf_counter()


def elapsed_time():
    return time.perf_counter() - program_start


# ---------------------------------------------------------
# Azure Speech configuration
# ---------------------------------------------------------

speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

speech_config.speech_recognition_language = SPEECH_LANGUAGE


audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)


recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config
)


# ---------------------------------------------------------
# Azure Translator configuration
# ---------------------------------------------------------

translator_key = os.getenv("AZURE_TRANSLATOR_KEY")
translator_endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")
translator_region = os.getenv("AZURE_TRANSLATOR_REGION")


def translate_text(text):

    url = f"{translator_endpoint}/translate"

    params = {
        "api-version": "3.0",
        "from": TRANSLATION_FROM,
        "to": TRANSLATION_TO,
    }

    headers = {
        "Ocp-Apim-Subscription-Key": translator_key,
        "Ocp-Apim-Subscription-Region": translator_region,
        "Content-Type": "application/json",
    }

    body = [
        {
            "text": text
        }
    ]

    start_time = time.perf_counter()

    response = requests.post(
        url,
        params=params,
        headers=headers,
        json=body,
        timeout=10,
    )

    translation_time = (
        time.perf_counter() - start_time
    )

    response.raise_for_status()

    result = response.json()

    translated_text = (
        result[0]["translations"][0]["text"]
    )

    return translated_text, translation_time


# ---------------------------------------------------------
# Azure Text-to-Speech configuration
# ---------------------------------------------------------

tts_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

tts_config.speech_synthesis_language = TTS_LANGUAGE
tts_config.speech_synthesis_voice_name = TTS_VOICE


tts_synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=tts_config
)


# ---------------------------------------------------------
# TTS timing variables
# ---------------------------------------------------------

tts_start_time = None
tts_first_audio_time = None


# ---------------------------------------------------------
# Current TTS job information
# ---------------------------------------------------------

current_job = None


# ---------------------------------------------------------
# TTS audio callback
# ---------------------------------------------------------

def on_tts_audio(event):

    global tts_first_audio_time

    if tts_first_audio_time is None:

        tts_first_audio_time = (
            time.perf_counter()
        )

        ttfa = (
            tts_first_audio_time
            - tts_start_time
        )

        print()
        print(
            "TTS time to first audio:"
            f" {ttfa:.3f}s"
        )


tts_synthesizer.synthesizing.connect(
    on_tts_audio
)


# ---------------------------------------------------------
# TTS worker
# ---------------------------------------------------------

def tts_worker():

    global tts_start_time
    global tts_first_audio_time
    global current_job

    while True:

        job = tts_queue.get()

        if job is None:

            tts_queue.task_done()

            break


        translated_text = job["text"]
        enqueue_time = job["enqueue_time"]


        # -------------------------------------------------
        # Queue wait time
        # -------------------------------------------------

        tts_start_time = time.perf_counter()

        queue_wait_time = (
            tts_start_time
            - enqueue_time
        )


        current_job = job


        print()
        print("--------------------------------")
        print("STARTING RUSSIAN TTS")
        print("--------------------------------")

        print(
            f"Queue wait time:"
            f" {queue_wait_time:.3f}s"
        )

        print(
            f"Queue depth:"
            f" {tts_queue.qsize()}"
        )


        tts_first_audio_time = None


        # -------------------------------------------------
        # TTS generation + playback
        # -------------------------------------------------

        result = tts_synthesizer.speak_text_async(
            translated_text
        ).get()


        total_tts_time = (
            time.perf_counter()
            - tts_start_time
        )


        # -------------------------------------------------
        # TTS result
        # -------------------------------------------------

        if (
            result.reason
            == speechsdk.ResultReason.SynthesizingAudioCompleted
        ):

            print()
            print("TTS completed.")

            print(
                "Total TTS time:"
                f" {total_tts_time:.3f}s"
            )


            if tts_first_audio_time is not None:

                ttfa = (
                    tts_first_audio_time
                    - tts_start_time
                )

                print(
                    "TTS TTFA:"
                    f" {ttfa:.3f}s"
                )


        elif (
            result.reason
            == speechsdk.ResultReason.Canceled
        ):

            cancellation = (
                speechsdk.SpeechSynthesisCancellationDetails(
                    result
                )
            )

            print()
            print("TTS CANCELED")

            print(
                "Reason:",
                cancellation.reason
            )


        current_job = None

        tts_queue.task_done()


# ---------------------------------------------------------
# Start TTS worker
# ---------------------------------------------------------

tts_thread = threading.Thread(
    target=tts_worker,
    daemon=True,
)

tts_thread.start()


# ---------------------------------------------------------
# Azure final speech result
# ---------------------------------------------------------

def on_recognized(event):

    if (
        event.result.reason
        != speechsdk.ResultReason.RecognizedSpeech
    ):
        return


    final_text = event.result.text.strip()


    if not final_text:
        return


    final_time = time.perf_counter()


    print()
    print("--------------------------------")
    print(
        f"[{elapsed_time():.2f}s] "
        "AZURE FINAL"
    )
    print("--------------------------------")

    print(final_text)


    # -----------------------------------------------------
    # Translation
    # -----------------------------------------------------

    try:

        translated_text, translation_time = (
            translate_text(final_text)
        )


        print()
        print(
            f"[{elapsed_time():.2f}s] "
            "RUSSIAN TRANSLATION"
        )

        print(translated_text)


        print()
        print(
            "Translation latency:"
            f" {translation_time:.3f}s"
        )


        # -------------------------------------------------
        # Add translation to TTS queue
        # -------------------------------------------------

        enqueue_time = time.perf_counter()


        job = {
            "text": translated_text,
            "final_time": final_time,
            "enqueue_time": enqueue_time,
        }


        tts_queue.put(job)


        print()
        print("--------------------------------")
        print("ADDED TO TTS QUEUE")
        print("--------------------------------")

        print(
            f"Queue depth:"
            f" {tts_queue.qsize()}"
        )


    except Exception as error:

        print()
        print("TRANSLATION ERROR:")
        print(error)

        return


# ---------------------------------------------------------
# Azure partial speech result
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# Connect Azure events
# ---------------------------------------------------------

recognizer.recognizing.connect(
    on_recognizing
)


recognizer.recognized.connect(
    on_recognized
)


# ---------------------------------------------------------
# Start
# ---------------------------------------------------------

print("--------------------------------")
print("SEAMLESS V13.1")
print("--------------------------------")
print()

print(
    "Azure Streaming STT"
    " → Translator"
    " → TTS Queue"
    " → Russian Speaker"
)

print()

print(
    "Speak 3–5 short sentences."
)

print()

print(
    "Try some sentences while"
    " Russian TTS is still speaking."
)

print()

print(
    "Press ENTER to stop."
)

print()


recognizer.start_continuous_recognition_async().get()


input()


# ---------------------------------------------------------
# Stop recognition
# ---------------------------------------------------------

recognizer.stop_continuous_recognition_async().get()


# ---------------------------------------------------------
# Wait for queued TTS jobs
# ---------------------------------------------------------

tts_queue.join()


# ---------------------------------------------------------
# Stop TTS worker
# ---------------------------------------------------------

tts_queue.put(None)

tts_thread.join()


print()
print("--------------------------------")
print("V13.1 TEST FINISHED")
print("--------------------------------")