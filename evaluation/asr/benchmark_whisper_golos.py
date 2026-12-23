import csv
import time

import torch
from datasets import load_dataset
from jiwer import wer, cer
from transformers import WhisperProcessor, WhisperForConditionalGeneration


MODEL_PATH = r"D:\HuggingFace\hub\models--feelmadrain--whisper-small-ru\snapshots\2ac139168b0441cb0daedfdee065fb79d3bc2bf6"

NUM_SAMPLES = 50
OUTPUT_CSV = "evaluation/asr/whisper_golos_baseline_50.csv"


print("Loading dataset...")
ds = load_dataset(
    "bond005/sberdevices_golos_10h_crowd",
    split=f"test[:{NUM_SAMPLES}]"
)

print("Loading processor...")
processor = WhisperProcessor.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Loading model...")
model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.eval()

references = []
predictions = []
results = []

start_time = time.perf_counter()

for i, sample in enumerate(ds, start=1):
    audio = sample["audio"]

    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt"
    )

    with torch.no_grad():
        ids = model.generate(inputs.input_features)

    prediction = processor.batch_decode(
        ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()

    reference = sample["transcription"].strip()

    references.append(reference)
    predictions.append(prediction)

    sample_wer = wer(reference, prediction)
    sample_cer = cer(reference, prediction)

    results.append({
        "sample": i,
        "reference": reference,
        "prediction": prediction,
        "wer": sample_wer,
        "cer": sample_cer
    })

    print(f"[{i}/{NUM_SAMPLES}]")
    print(f"REF : {reference}")
    print(f"PRED: {prediction}")
    print(f"WER : {sample_wer * 100:.2f}%")
    print(f"CER : {sample_cer * 100:.2f}%")
    print()

elapsed = time.perf_counter() - start_time

word_error_rate = wer(references, predictions)
character_error_rate = cer(references, predictions)

# Save detailed results
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["sample", "reference", "prediction", "wer", "cer"]
    )

    writer.writeheader()
    writer.writerows(results)

print("=" * 60)
print("WHISPER-SMALL-RU CPU BASELINE")
print("=" * 60)
print(f"Samples:        {NUM_SAMPLES}")
print(f"Total time:     {elapsed:.2f} seconds")
print(f"Avg/sample:     {elapsed / NUM_SAMPLES:.2f} seconds")
print(f"WER:            {word_error_rate * 100:.2f}%")
print(f"CER:            {character_error_rate * 100:.2f}%")
print("=" * 60)

print()
print(f"Detailed results saved to:")
print(OUTPUT_CSV)