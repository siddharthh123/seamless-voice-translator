
import csv
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "asr" / "azure_golos_test_results"
AUDIO_DIR = OUTPUT_DIR / "audio"
MANIFEST_PATH = OUTPUT_DIR / "golos_sample_manifest.csv"

ASR_PYTHON = PROJECT_ROOT / ".venv-asr" / "Scripts" / "python.exe"
SAMPLE_COUNT = 20


def main():
    if not ASR_PYTHON.exists():
        raise FileNotFoundError(f"ASR Python not found: {ASR_PYTHON}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    # Run dataset loading and audio export inside the separate ASR environment.
    exporter = r'''
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset

output_dir = Path(sys.argv[1])
audio_dir = output_dir / "audio"
sample_count = int(sys.argv[2])
'''

    # Keep the embedded script self-contained.
    exporter = r'''
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset

output_dir = Path(sys.argv[1])
audio_dir = output_dir / "audio"
sample_count = int(sys.argv[2])

dataset = load_dataset(
    "bond005/sberdevices_golos_10h_crowd",
    split="test"
)

rows = []
index = 0

for example in dataset:
    reference = example.get("transcription")

    if not isinstance(reference, str) or not reference.strip():
        continue

    audio = example["audio"]
    
    if isinstance(audio, dict):
        samples = np.asarray(audio["array"], dtype=np.float32)
        sample_rate = int(audio["sampling_rate"])
    else:
        decoded = audio.get_all_samples()
        samples = decoded.data.cpu().numpy()
    
        if samples.ndim == 2:
            samples = samples.mean(axis=0)
    
        samples = np.asarray(samples, dtype=np.float32)
        sample_rate = int(decoded.sample_rate)
    
    if samples.size == 0:
        continue

    if samples.size == 0:
        continue

    filename = f"golos_{index + 1:03d}.wav"
    audio_path = audio_dir / filename

    sf.write(str(audio_path), samples, sample_rate)

    rows.append({
        "sample_id": index + 1,
        "audio_file": str(Path("audio") / filename),
        "reference": reference.strip(),
        "sampling_rate": sample_rate,
        "duration_seconds": round(len(samples) / sample_rate, 4),
    })

    index += 1
    if index >= sample_count:
        break
if not rows:
    raise RuntimeError(
        "No recordings were exported. Check audio decoding and dataset output."
    )
with open(output_dir / "golos_sample_manifest.csv", "w",
          encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "sample_id", "audio_file", "reference",
        "sampling_rate", "duration_seconds"
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"Exported recordings: {len(rows)}")
print(f"Manifest: {output_dir / 'golos_sample_manifest.csv'}")
print(f"Audio folder: {audio_dir}")
print(f"Total audio seconds: {sum(r['duration_seconds'] for r in rows):.2f}")
'''

    result = subprocess.run(
        [
            str(ASR_PYTHON),
            "-c",
            "import sys\n" + exporter,
            str(OUTPUT_DIR),
            str(SAMPLE_COUNT),
        ],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
    )

    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Golos sample export failed.")

    print("Export complete.")


if __name__ == "__main__":
    main()
