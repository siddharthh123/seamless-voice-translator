import torch
from datasets import load_dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

MODEL_PATH = r"D:\HuggingFace\hub\models--feelmadrain--whisper-small-ru\snapshots\2ac139168b0441cb0daedfdee065fb79d3bc2bf6"

print("Loading processor...")
processor = WhisperProcessor.from_pretrained(MODEL_PATH)

print("Loading model...")
model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)

# Explicitly configure Russian ASR.
model.generation_config.language = "ru"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

print("Loading 8 training examples...")
dataset = load_dataset(
    "bond005/sberdevices_golos_10h_crowd",
    split="train[:8]"
)


def prepare_example(example):
    audio = example["audio"]

    input_features = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    labels = processor.tokenizer(
        example["transcription"]
    ).input_ids

    return {
        "input_features": input_features,
        "labels": labels,
    }


print("Preparing examples...")
dataset = dataset.map(
    prepare_example,
    remove_columns=dataset.column_names,
)

print("Prepared dataset:", dataset)


class DataCollatorSpeechSeq2Seq:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        input_features = [
            {"input_features": feature["input_features"]}
            for feature in features
        ]

        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt",
        )

        label_features = [
            {"input_ids": feature["labels"]}
            for feature in features
        ]

        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1),
            -100,
        )

        batch["labels"] = labels

        return batch


data_collator = DataCollatorSpeechSeq2Seq(processor)

print("Creating trainer...")

training_args = Seq2SeqTrainingArguments(
    output_dir="models/asr/smoke_test",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=1e-5,
    max_steps=2,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    fp16=False,
    dataloader_num_workers=0,
    remove_unused_columns=False,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset,
    data_collator=data_collator,
    processing_class=processor,
)

print("\nStarting 2-step smoke test...")
print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")

trainer.train()

print("\n" + "=" * 60)
print("SMOKE TEST COMPLETED SUCCESSFULLY")
print("=" * 60)