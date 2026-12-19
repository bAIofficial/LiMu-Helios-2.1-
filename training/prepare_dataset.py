"""Prepare clean train/validation splits for LoRA or QLoRA fine-tuning."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = Path(__file__).resolve().parent
# training/tokenize.py must not shadow the standard-library tokenize module.
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))

from training.clean_dataset import DatasetError, clean_records, read_jsonl  # noqa: E402


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    *,
    validation_ratio: float = 0.1,
    seed: int = 42,
    min_chars: int = 10,
    max_chars: int = 20_000,
) -> dict[str, Any]:
    if not (0.0 <= validation_ratio < 1.0):
        raise DatasetError("validation_ratio must be in [0.0, 1.0).")
    raw = read_jsonl(Path(input_path))
    cleaned, report = clean_records(raw, min_chars=min_chars, max_chars=max_chars)
    if not cleaned:
        raise DatasetError(f"No valid training examples found in {input_path}: {report.to_dict()}")
    shuffled = list(cleaned)
    random.Random(seed).shuffle(shuffled)
    validation_count = int(round(len(shuffled) * validation_ratio)) if len(shuffled) > 1 else 0
    validation_count = min(validation_count, len(shuffled) - 1) if len(shuffled) > 1 else 0
    validation = shuffled[:validation_count]
    train = shuffled[validation_count:]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(train_path, train)
    write_jsonl(validation_path, validation)
    manifest: dict[str, Any] = {
        "format": "limu-helios-sft-v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": str(input_path),
        "train_file": train_path.name,
        "validation_file": validation_path.name,
        "train_examples": len(train),
        "validation_examples": len(validation),
        "validation_ratio": validation_ratio,
        "seed": seed,
        "cleaning": report.to_dict(),
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare train/validation JSONL files for fine-tuning.")
    parser.add_argument("--input", required=True, help="Raw JSONL dataset")
    parser.add_argument("--output-dir", required=True, help="Directory for train.jsonl and validation.jsonl")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        manifest = prepare_dataset(
            Path(args.input), Path(args.output_dir), validation_ratio=args.validation_ratio, seed=args.seed
        )
    except DatasetError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
