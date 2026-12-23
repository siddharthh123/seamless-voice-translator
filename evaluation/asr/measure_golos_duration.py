from datasets import load_dataset
import time

print("Loading Golos 10h subset...")
start = time.time()

ds = load_dataset("bond005/sberdevices_golos_10h_crowd")

print(f"Dataset loaded in {time.time() - start:.1f}s")
print()

total_duration = 0.0

for split_name in ds:
    split_duration = 0.0

    print(f"Measuring {split_name} ({len(ds[split_name])} examples)...")

    for i, example in enumerate(ds[split_name]):
        audio = example["audio"]
        duration = len(audio["array"]) / audio["sampling_rate"]
        split_duration += duration

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ds[split_name])}")

    total_duration += split_duration

    print(
        f"{split_name}: "
        f"{split_duration / 3600:.3f} hours "
        f"({split_duration / 60:.1f} minutes)"
    )
    print()

print("=" * 50)
print(f"TOTAL: {total_duration / 3600:.3f} hours")
print(f"TOTAL: {total_duration / 60:.1f} minutes")
print("=" * 50)