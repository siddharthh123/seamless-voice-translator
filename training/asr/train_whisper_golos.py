import sys
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch
from datasets import load_dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate


# ============================================================
# SMOKE TEST MODE
# ============================================================

SMOKE_TEST = "--smoke-test" in sys.argv


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r"D:\HuggingFace\hub\models--feelmadrain--whisper-small-ru\snapshots\2ac139168b0441cb0daedfdee065fb79d3bc2bf6"

OUTPUT_DIR = r"models\asr\whisper-small-ru-golos"

DATASET_NAME = "bond005/sberdevices_golos_10h_crowd"
GRAD_ACCUMULATION = 8
LEARNING_RATE = 1e-5
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8

NUM_EPOCHS = 1 if SMOKE_TEST else 3

SAVE_STEPS = 500
EVAL_STEPS = 500
LOGGING_STEPS = 50

NUM_WORKERS = 0


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("WHISPER-SMALL-RU + GOLOS TRAINING")
print("=" * 60)
print(f"Device:       {DEVICE}")
print(f"PyTorch:      {torch.__version__}")
print(f"CUDA:         {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU:          {torch.cuda.get_device_name(0)}")
    print(
        f"GPU memory:   "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )

print(f"Model:        {MODEL_PATH}")
print(f"Dataset:      {DATASET_NAME}")
print(f"Output:       {OUTPUT_DIR}")
print(f"Smoke test:   {SMOKE_TEST}")
print("=" * 60)


# ============================================================
# LOAD PROCESSOR
# ============================================================

print("\nLoading processor...")

processor = WhisperProcessor.from_pretrained(MODEL_PATH)

print("Processor loaded.")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)

# Explicit Russian transcription configuration.
model.generation_config.language = "ru"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

print("Model loaded.")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading Golos dataset...")

dataset = load_dataset(DATASET_NAME)

print(dataset)

print(f"Train samples:      {len(dataset['train'])}")
print(f"Validation samples: {len(dataset['validation'])}")
print(f"Test samples:       {len(dataset['test'])}")


# ============================================================
# PREPROCESSING
# ============================================================

def prepare_example(example):
    audio = example["audio"]

    input_features = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]

    labels = processor.tokenizer(
        example["transcription"]
    ).input_ids

    return {
        "input_features": input_features,
        "labels": labels,
    }


# IMPORTANT:
# In smoke-test mode we select the tiny subsets BEFORE
# preprocessing, so we do not process the entire dataset.

if SMOKE_TEST:
    print(
        "\nSMOKE TEST: "
        "using only 8 training examples and 2 validation examples"
    )

    train_source = dataset["train"].select(range(8))
    validation_source = dataset["validation"].select(range(2))

else:
    train_source = dataset["train"]
    validation_source = dataset["validation"]


print("\nPreparing training dataset...")

train_dataset = train_source.map(
    prepare_example,
    remove_columns=train_source.column_names,
    desc="Preparing train dataset",
)


print("\nPreparing validation dataset...")

validation_dataset = validation_source.map(
    prepare_example,
    remove_columns=validation_source.column_names,
    desc="Preparing validation dataset",
)


print("\nPrepared datasets:")
print(f"Training examples:   {len(train_dataset)}")
print(f"Validation examples: {len(validation_dataset)}")


# ============================================================
# DATA COLLATOR
# ============================================================

@dataclass
class DataCollatorSpeechSeq2Seq:

    processor: Any

    def __call__(
        self,
        features: List[Dict[str, Union[List[int], torch.Tensor]]],
    ) -> Dict[str, torch.Tensor]:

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

        # Remove BOS token if already present.
        if (
            labels[:, 0]
            == self.processor.tokenizer.bos_token_id
        ).all():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


data_collator = DataCollatorSpeechSeq2Seq(
    processor=processor
)


# ============================================================
# WER METRIC
# ============================================================

print("\nLoading WER metric...")

wer_metric = evaluate.load("wer")

print("WER metric loaded.")


def compute_metrics(pred):

    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # Replace ignored labels with padding token.
    label_ids[label_ids == -100] = (
        processor.tokenizer.pad_token_id
    )

    pred_str = processor.tokenizer.batch_decode(
        pred_ids,
        skip_special_tokens=True,
    )

    label_str = processor.tokenizer.batch_decode(
        label_ids,
        skip_special_tokens=True,
    )

    wer = wer_metric.compute(
        predictions=pred_str,
        references=label_str,
    )

    return {
        "wer": wer,
    }


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

use_fp16 = torch.cuda.is_available()

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUMULATION,
    learning_rate=LEARNING_RATE,
    num_train_epochs=NUM_EPOCHS,
    max_steps=1 if SMOKE_TEST else -1,

    eval_strategy="steps",
    eval_steps=500,
    save_strategy="steps",
    save_steps=500,

    logging_steps=50,

    predict_with_generate=True,
    generation_max_length=225,

    remove_unused_columns=False,
    dataloader_num_workers=0,
    dataloader_pin_memory=False,

    fp16=torch.cuda.is_available(),

    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,

    report_to="none",
)


# ============================================================
# TRAINER
# ============================================================

print("\nCreating trainer...")

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,

    train_dataset=train_dataset,
    eval_dataset=validation_dataset,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    processing_class=processor,
)

print("Trainer created.")


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 60)

if SMOKE_TEST:

    print("STARTING 1-STEP SMOKE TEST")
    print("=" * 60)

    trainer.train()

    print("\n" + "=" * 60)
    print("SMOKE TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)

else:

    print("STARTING FULL TRAINING")
    print("=" * 60)

    trainer.train()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Model saved to:")
    print(OUTPUT_DIR)

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)