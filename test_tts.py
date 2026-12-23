import os
import time

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION"),
)

speech_config.speech_synthesis_voice_name = "ru-RU-SvetlanaNeural"


audio_config = speechsdk.audio.AudioOutputConfig(
    use_default_speaker=True
)


synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=speech_config,
    audio_config=audio_config,
)


text = "Привет, как дела? Я проверяю задержку голосового перевода."


first_audio_time = None


def on_synthesizing(event):
    global first_audio_time

    if first_audio_time is None:
        first_audio_time = time.perf_counter()


synthesizer.synthesizing.connect(on_synthesizing)


print("Starting Russian speech synthesis...")

start_time = time.perf_counter()

result = synthesizer.speak_text_async(text).get()

end_time = time.perf_counter()


if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:

    print("Russian speech synthesis completed.")

    if first_audio_time is not None:
        first_audio_latency = first_audio_time - start_time
        print(f"Time to first audio: {first_audio_latency:.2f} seconds")

    total_time = end_time - start_time
    print(f"Total synthesis/playback time: {total_time:.2f} seconds")


elif result.reason == speechsdk.ResultReason.Canceled:

    cancellation = result.cancellation_details

    print("Speech synthesis canceled.")
    print("Reason:", cancellation.reason)
    print("Error:", cancellation.error_details)