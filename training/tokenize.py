"""Chat-template tokenization and token-length statistics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = Path(__file__).resolve().parent
# training/tokenize.py must not shadow the standard-library tokenize module.
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))

from training.clean_dataset import DatasetError, clean_records, read_jsonl  # noqa: E402


def _fallback_render(messages: list[dict[str, str]]) -> str:
    """Used only when a tokenizer has no chat template (for example tiny test models)."""
    parts: list[str] = []
    for message in messages:
        role = message["role"].capitalize()
        parts.append(f"{role}: {message['content']}")
    parts.append("Assistant:")
    return "\n\n".join(parts) + "\n"


def render_chat(messages: list[dict[str, str]], tokenizer: Any) -> str:
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if isinstance(rendered, str):
            return rendered
    return _fallback_render(messages)


def tokenize_messages(messages: list[dict[str, str]], tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    """Tokenize one conversation. Truncation keeps the most recent tokens."""
    if getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            truncation=True,
            max_length=max_length,
            return_dict=False,
        )
        if isinstance(encoded, dict):
            input_ids = list(encoded.get("input_ids", []))
        else:
            input_ids = list(encoded)
    else:
        encoded_ids = tokenizer(
            _fallback_render(messages), truncation=True, max_length=max_length, add_special_tokens=False
        )
        input_ids = list(encoded_ids["input_ids"])
    if not input_ids:
        return {"input_ids": [], "attention_mask": [], "labels": []}
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": list(input_ids)}


def tokenize_records(records: list[dict[str, Any]], tokenizer: Any, max_length: int) -> list[dict[str, list[int]]]:
    tokenized: list[dict[str, list[int]]] = []
    for record in records:
        item = tokenize_messages(record["messages"], tokenizer, max_length)
        if len(item["input_ids"]) >= 2:
            tokenized.append(item)
    return tokenized


def length_statistics(tokenized: list[dict[str, list[int]]]) -> dict[str, Any]:
    lengths = sorted(len(item["input_ids"]) for item in tokenized)
    if not lengths:
        return {"count": 0, "min": 0, "mean": 0.0, "p95": 0, "max": 0}
    p95_index = min(len(lengths) - 1, int(round(0.95 * (len(lengths) - 1))))
    return {
        "count": len(lengths),
        "min": lengths[0],
        "mean": round(sum(lengths) / len(lengths), 2),
        "p95": lengths[p95_index],
        "max": lengths[-1],
    }


def tokenize_file(
    input_path: Path,
    model_name: str,
    max_length: int = 512,
    *,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise DatasetError("Tokenization needs transformers. Install requirements-training.txt.") from exc
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as exc:
            raise DatasetError(f"Cannot load tokenizer '{model_name}': {exc}") from exc
    records, report = clean_records(read_jsonl(Path(input_path)))
    if not records:
        raise DatasetError(f"No valid records in {input_path}: {report.to_dict()}")
    tokenized = tokenize_records(records, tokenizer, max_length)
    stats = length_statistics(tokenized)
    return {
        "model": model_name,
        "input": str(input_path),
        "max_length": max_length,
        "records": len(records),
        "valid_tokenized": len(tokenized),
        "tokens": stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tokenize a chat JSONL dataset and report length statistics.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True, help="Base model name or local path for the tokenizer")
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args(argv)
    try:
        result = tokenize_file(Path(args.input), args.model, args.max_length)
    except DatasetError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
