import argparse
import csv
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from jiwer import wer, cer
from transformers import WhisperProcessor, WhisperForConditionalGeneration


# ============================================================
# CONFIG
# ============================================================

DATASET_NAME = "bond005/sberdevices_golos_10h_crowd"

BASE_MODEL = (
    r"D:\HuggingFace\hub\models--feelmadrain--whisper-small-ru"
    r"\snapshots\2ac139168b0441cb0daedfdee065fb79d3bc2bf6"
)

FINETUNED_MODEL = r"models\asr\whisper-small-ru-golos"

OUTPUT_DIR = Path("evaluation") / "asr" / "whisper_golos_test_results"

MAX_NEW_TOKENS = 225


# ============================================================
# TEXT
# ============================================================

def normalize(text):
    return " ".join(str(text).strip().lower().split())


# ============================================================
# MODEL
# ============================================================

def load_model(model_path, device):
    print(f"\nLoading model:")
    print(model_path)

    processor = WhisperProcessor.from_pretrained(model_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_path)

    model.generation_config.language = "ru"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    model.to(device)
    model.eval()

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {device}")

    return processor, model


# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def transcribe_batch(model, processor, audio_arrays, device):

    inputs = processor.feature_extractor(
        audio_arrays,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
    )

    input_features = inputs.input_features.to(device)

    attention_mask = getattr(inputs, "attention_mask", None)

    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    generated = model.generate(
        input_features=input_features,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    predictions = processor.tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
    )

    return [normalize(x) for x in predictions]


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model_name,
    model_path,
    dataset,
    device,
    batch_size,
):

    processor, model = load_model(model_path, device)

    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{model_name}_predictions.csv"

    references = []
    predictions = []

    total_audio_seconds = 0
    total_inference_seconds = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "index",
            "reference",
            "prediction",
            "WER",
            "CER",
            "audio_seconds",
            "inference_seconds",
        ])

        for start in range(0, len(dataset), batch_size):

            end = min(start + batch_size, len(dataset))

            batch = dataset[start:end]

            audio_arrays = []
            batch_references = []
            durations = []

            for audio, reference in zip(
                batch["audio"],
                batch["transcription"],
            ):

                audio_array = audio["array"]
                sample_rate = audio["sampling_rate"]

                if sample_rate != 16000:
                    raise ValueError(
                        f"Expected 16 kHz audio, got {sample_rate}"
                    )

                audio_arrays.append(audio_array)

                reference = normalize(reference)
                batch_references.append(reference)

                durations.append(
                    len(audio_array) / sample_rate
                )

            start_time = time.perf_counter()

            batch_predictions = transcribe_batch(
                model,
                processor,
                audio_arrays,
                device,
            )

            inference_time = (
                time.perf_counter() - start_time
            )

            total_inference_seconds += inference_time
            total_audio_seconds += sum(durations)

            for i, (reference, prediction, duration) in enumerate(
                zip(
                    batch_references,
                    batch_predictions,
                    durations,
                )
            ):

                sample_wer = wer(reference, prediction)
                sample_cer = cer(reference, prediction)

                index = start + i

                writer.writerow([
                    index,
                    reference,
                    prediction,
                    sample_wer,
                    sample_cer,
                    duration,
                    inference_time,
                ])

                references.append(reference)
                predictions.append(prediction)

            if end % 100 == 0 or end == len(dataset):

                print(
                    f"Processed {end}/{len(dataset)} "
                    f"({100 * end / len(dataset):.1f}%)"
                )

    overall_wer = wer(references, predictions)
    overall_cer = cer(references, predictions)

    results = {
        "model": model_name,
        "model_path": model_path,
        "dataset": DATASET_NAME,
        "samples": len(dataset),
        "WER": overall_wer,
        "CER": overall_cer,
        "total_audio_seconds": total_audio_seconds,
        "total_audio_hours": total_audio_seconds / 3600,
        "total_inference_seconds": total_inference_seconds,
        "real_time_factor": (
            total_inference_seconds / total_audio_seconds
        ),
    }

    json_path = output_dir / f"{model_name}_results.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(f"Samples:          {len(dataset)}")
    print(f"WER:              {overall_wer * 100:.2f}%")
    print(f"CER:              {overall_cer * 100:.2f}%")
    print(
        f"Audio duration:   "
        f"{total_audio_seconds / 3600:.2f} hours"
    )
    print(
        f"Inference time:   "
        f"{total_inference_seconds / 60:.2f} minutes"
    )
    print(
        f"Real-time factor: "
        f"{results['real_time_factor']:.4f}"
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["base", "finetuned", "both"],
        default="both",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of test samples. Omit for all 9,994.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("GOLOS TEST-SET EVALUATION")
    print("=" * 60)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(f"Device: {device}")

    print("\nLoading Golos test set...")

    dataset = load_dataset(
        DATASET_NAME,
        split="test",
    )

    print(
        f"Full test set: {len(dataset)} samples"
    )

    if args.limit is not None:

        dataset = dataset.select(
            range(min(args.limit, len(dataset)))
        )

        print(
            f"LIMIT MODE: {len(dataset)} samples"
        )

    results = {}

    if args.model in ["base", "both"]:

        results["base"] = evaluate(
            "base_whisper_small_ru",
            BASE_MODEL,
            dataset,
            device,
            args.batch_size,
        )

    if args.model in ["finetuned", "both"]:

        results["finetuned"] = evaluate(
            "finetuned_whisper_small_ru_golos",
            FINETUNED_MODEL,
            dataset,
            device,
            args.batch_size,
        )

    if "base" in results and "finetuned" in results:

        base_wer = results["base"]["WER"]
        fine_wer = results["finetuned"]["WER"]

        base_cer = results["base"]["CER"]
        fine_cer = results["finetuned"]["CER"]

        print("\n" + "=" * 60)
        print("BASE vs FINE-TUNED")
        print("=" * 60)

        print(
            f"Base WER:       {base_wer * 100:.2f}%"
        )

        print(
            f"Fine-tuned WER: {fine_wer * 100:.2f}%"
        )

        print(
            f"WER change:     "
            f"{(fine_wer - base_wer) * 100:+.2f} "
            f"percentage points"
        )

        print(
            f"\nBase CER:       {base_cer * 100:.2f}%"
        )

        print(
            f"Fine-tuned CER: {fine_cer * 100:.2f}%"
        )

        print(
            f"CER change:     "
            f"{(fine_cer - base_cer) * 100:+.2f} "
            f"percentage points"
        )

        comparison_path = (
            OUTPUT_DIR / "base_vs_finetuned.json"
        )

        with open(
            comparison_path,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                results,
                f,
                indent=2,
                ensure_ascii=False,
            )

    print(
        f"\nResults directory:"
        f"\n{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()