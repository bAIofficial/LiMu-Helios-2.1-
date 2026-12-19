"""Validate, normalize and de-duplicate supervised fine-tuning datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_ROLES = {"system", "user", "assistant"}
MAX_MESSAGE_CHARS = 50_000


class DatasetError(RuntimeError):
    """Raised when a dataset file cannot be processed."""


@dataclass
class CleanReport:
    input_path: str
    output_path: str | None = None
    total_records: int = 0
    kept: int = 0
    duplicates: int = 0
    invalid: int = 0
    too_short: int = 0
    too_long: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_messages(raw: Any) -> list[dict[str, str]] | None:
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    messages: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        role = str(item.get("role", "")).strip().lower()
        content = item.get("content")
        if role not in ALLOWED_ROLES or not isinstance(content, str) or not content.strip():
            return None
        if len(content) > MAX_MESSAGE_CHARS:
            return None
        messages.append({"role": role, "content": content.strip()})
    roles = [message["role"] for message in messages]
    if "user" not in roles or "assistant" not in roles:
        return None
    if roles[-1] != "assistant" or roles[0] == "assistant":
        return None
    return messages


def normalize_record(record: Any) -> list[dict[str, str]] | None:
    """Accept chat messages, instruction/input/output, prompt/response or user/assistant."""
    if not isinstance(record, dict):
        return None
    if "messages" in record:
        return _clean_messages(record.get("messages"))
    if "instruction" in record and isinstance(record.get("instruction"), str):
        instruction = record["instruction"].strip()
        extra = str(record.get("input") or "").strip()
        output = record.get("output")
        if not isinstance(output, str) or not instruction:
            return None
        prompt = instruction + (f"\n\n{extra}" if extra else "")
        return _clean_messages([{"role": "user", "content": prompt}, {"role": "assistant", "content": output}])
    if isinstance(record.get("prompt"), str) and isinstance(record.get("response"), str):
        return _clean_messages(
            [{"role": "user", "content": record["prompt"]}, {"role": "assistant", "content": record["response"]}]
        )
    if isinstance(record.get("user"), str) and isinstance(record.get("assistant"), str):
        return _clean_messages(
            [{"role": "user", "content": record["user"]}, {"role": "assistant", "content": record["assistant"]}]
        )
    return None


def read_jsonl(path: Path) -> list[Any]:
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")
    records: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}: invalid JSON on line {number}: {exc}") from exc
    return records


def clean_records(
    records: list[Any],
    *,
    min_chars: int = 10,
    max_chars: int = 20_000,
) -> tuple[list[dict[str, list[dict[str, str]]]], CleanReport]:
    """Return cleaned records ({'messages': [...]}) and a report."""
    cleaned: list[dict[str, list[dict[str, str]]]] = []
    seen: set[str] = set()
    report = CleanReport(input_path="")
    for index, record in enumerate(records, start=1):
        report.total_records += 1
        messages = normalize_record(record)
        if messages is None:
            report.invalid += 1
            if len(report.errors) < 10:
                report.errors.append(f"record {index}: unsupported structure or missing user/assistant messages")
            continue
        assistant_chars = sum(len(message["content"]) for message in messages if message["role"] == "assistant")
        text_chars = sum(len(message["content"]) for message in messages)
        if assistant_chars < min_chars:
            report.too_short += 1
            continue
        if text_chars > max_chars:
            report.too_long += 1
            continue
        canonical = json.dumps({"messages": messages}, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest in seen:
            report.duplicates += 1
            continue
        seen.add(digest)
        cleaned.append({"messages": messages})
        report.kept += 1
    return cleaned, report


def clean_jsonl(
    input_path: Path,
    output_path: Path | None = None,
    *,
    min_chars: int = 10,
    max_chars: int = 20_000,
) -> CleanReport:
    records = read_jsonl(Path(input_path))
    cleaned, report = clean_records(records, min_chars=min_chars, max_chars=max_chars)
    report.input_path = str(input_path)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in cleaned:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        report.output_path = str(output_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean and validate a JSONL fine-tuning dataset.")
    parser.add_argument("--input", required=True, help="Raw JSONL file")
    parser.add_argument("--output", default=None, help="Cleaned JSONL output (default: <input>.clean.jsonl)")
    parser.add_argument("--min-chars", type=int, default=10, help="Minimum characters in assistant answers")
    parser.add_argument("--max-chars", type=int, default=20_000, help="Maximum total characters per example")
    args = parser.parse_args(argv)
    output = Path(args.output) if args.output else Path(args.input).with_suffix(".clean.jsonl")
    try:
        report = clean_jsonl(Path(args.input), output, min_chars=args.min_chars, max_chars=args.max_chars)
    except DatasetError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.kept > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
