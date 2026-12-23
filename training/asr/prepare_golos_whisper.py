from datasets import load_dataset
from transformers import WhisperProcessor

MODEL_PATH = r"D:\HuggingFace\hub\models--feelmadrain--whisper-small-ru\snapshots\2ac139168b0441cb0daedfdee065fb79d3bc2bf6"

print("Loading processor...")
processor = WhisperProcessor.from_pretrained(MODEL_PATH)

print("Loading 5 training examples...")
dataset = load_dataset(
    "bond005/sberdevices_golos_10h_crowd",
    split="train[:5]"
)

print("Processing examples...")

for i, example in enumerate(dataset):
    audio = example["audio"]

    input_features = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    labels = processor.tokenizer(
        example["transcription"]
    ).input_ids

    print(f"\nSample {i + 1}")
    print("  Duration:", round(len(audio["array"]) / audio["sampling_rate"], 2), "sec")
    print("  Input features:", input_features.shape)
    print("  Label tokens:", len(labels))
    print("  Text:", example["transcription"])

print("\nPreprocessing test completed successfully.")