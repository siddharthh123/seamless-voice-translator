import os

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


MIN_STABLE_UPDATES = 2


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


previous_words = []

stable_words = []

stable_update_count = 0

emitted_word_count = 0

chunk_buffer = []


def find_common_prefix(previous, current):

    common_words = []

    for old_word, new_word in zip(previous, current):

        if old_word.lower() == new_word.lower():
            common_words.append(new_word)

        else:
            break

    return common_words


def on_recognizing(event):

    global previous_words
    global stable_words
    global stable_update_count
    global emitted_word_count
    global chunk_buffer

    text = event.result.text.strip()

    if not text:
        return

    current_words = text.split()

    common_words = find_common_prefix(
        previous_words,
        current_words
    )

    print()
    print("Partial:", text)

    if common_words:

        if common_words == stable_words:

            stable_update_count += 1

        else:

            stable_words = common_words
            stable_update_count = 1

        print(
            "Candidate stable:",
            " ".join(stable_words)
        )

        print(
            "Stable updates:",
            stable_update_count
        )

        if stable_update_count >= MIN_STABLE_UPDATES:

            if len(stable_words) > emitted_word_count:

                new_words = stable_words[emitted_word_count:]

                if new_words:

                    new_text = " ".join(new_words)

                    chunk_buffer.extend(new_words)

                    print(
                        "CONFIRMED:",
                        new_text
                    )

                    print(
                        "BUFFER:",
                        " ".join(chunk_buffer)
                    )

                    emitted_word_count = len(stable_words)

    previous_words = current_words


def on_recognized(event):

    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:

        text = event.result.text.strip()

        if text:

            print()
            print("FINAL:", text)


recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)


print("--------------------------------")
print("SEAMLESS CONFIDENT CHUNK TEST")
print("--------------------------------")
print()
print("Speak naturally.")
print("Press ENTER when finished.")
print()


recognizer.start_continuous_recognition_async().get()

input()

recognizer.stop_continuous_recognition_async().get()


print()
print("--------------------------------")
print("FINAL BUFFER")
print("--------------------------------")

if chunk_buffer:

    print(" ".join(chunk_buffer))

else:

    print("(empty)")


print()
print("Confident chunk test finished.")