
import os
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

key = os.getenv("AZURE_SPEECH_KEY")
region = os.getenv("AZURE_SPEECH_REGION")
endpoint = os.getenv("AZURE_SPEECH_ENDPOINT")

audio = (
    ROOT / "evaluation" / "asr" / "azure_golos_test_results"
    / "audio" / "golos_002.wav"
)

print("Key configured:", bool(key))
print("Region configured:", bool(region))
print("Endpoint configured:", bool(endpoint))
print("Audio exists:", audio.exists())

config = speechsdk.SpeechConfig(subscription=key, region=region)
config.speech_recognition_language = "ru-RU"

audio_config = speechsdk.audio.AudioConfig(filename=str(audio))
recognizer = speechsdk.SpeechRecognizer(
    speech_config=config,
    audio_config=audio_config,
)

result = recognizer.recognize_once_async().get()

print("Result reason:", result.reason)

if result.reason == speechsdk.ResultReason.RecognizedSpeech:
    print("Recognized:", result.text)
elif result.reason == speechsdk.ResultReason.NoMatch:
    print("NoMatch:", result.no_match_details)
elif result.reason == speechsdk.ResultReason.Canceled:
    details = speechsdk.CancellationDetails(result)
    print("Cancellation reason:", details.reason)
    print("Error code:", details.error_code)
    print("Error details:", details.error_details)
