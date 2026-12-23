from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch

MODEL_PATH = r"D:\HuggingFace\hub\models--feelmadrain--whisper-small-ru\snapshots\2ac139168b0441cb0daedfdee065fb79d3bc2bf6"

print("Loading dataset...")
ds = load_dataset(
    "bond005/sberdevices_golos_10h_crowd",
    split="test[:1]"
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

audio = ds[0]["audio"]

inputs = processor(
    audio["array"],
    sampling_rate=audio["sampling_rate"],
    return_tensors="pt"
)

print("Running inference...")

with torch.no_grad():
    ids = model.generate(inputs.input_features)

prediction = processor.batch_decode(
    ids,
    skip_special_tokens=True
)[0]

print()
print("REFERENCE:")
print(ds[0]["transcription"])

print()
print("PREDICTED:")
print(prediction)