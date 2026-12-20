"""English dataset pipeline for the Helios from-scratch language model.

Stages:
    fetch    Download permitted sources with resume support and checksums.
    filter   Validate, detect English, clean, deduplicate and quality-filter documents.
    tokenize Tokenize cleaned documents into binary shards and write a versioned manifest.

All statistics in the manifest come from the files that were actually processed.
Incremental runs skip documents whose content hash was already ingested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from array import array
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from helios_lm.tokenizer import ByteBPETokenizer

MIN_FREE_DISK_MB = 512
ENGLISH_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being below between both but
    by can could did do does doing down during each few for from further had has have having he her here hers herself
    him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their theirs them themselves then
    there these they this those through to too under until up very was we were what when where which while who whom why
    will with would you your yours yourself yourselves also may many one two first new used use into than then them
    """.split()
)

SOURCES: dict[str, dict[str, Any]] = {
    "wikitext2": {
        "title": "WikiText-2 (raw) - English Wikipedia subset",
        "homepage": "https://huggingface.co/datasets/Salesforce/wikitext",
        "license": "CC BY-SA 3.0 and GFDL (Wikipedia text; see source page for attribution)",
        "language": "en",
        "format": "parquet",
        "column": "text",
        "files": {
            "train": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
            "validation": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
            "test": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        },
    },
    "tiny_stories": {
        "title": "TinyStories (validation split)",
        "homepage": "https://huggingface.co/datasets/roneneldan/TinyStories",
        "license": "CDLA-Sharing-1.0 (see source page)",
        "language": "en",
        "format": "text",
        "column": None,
        "files": {
            "validation": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        },
    },
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class DataError(RuntimeError):
    """Raised when the dataset pipeline cannot continue."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_log(log_path: Path, event: str, **fields: Any) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": now_iso(), "event": event, **fields}
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def human_bytes(value: int | float) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def check_disk_space(path: Path, required_bytes: int = 0) -> None:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    free_mb = shutil.disk_usage(target).free / (1024 * 1024)
    needed_mb = required_bytes / (1024 * 1024) + MIN_FREE_DISK_MB
    if free_mb < needed_mb:
        raise DataError(f"Not enough disk space at {target}: {free_mb:.0f} MB free, about {needed_mb:.0f} MB needed.")


def download_resumable(
    url: str,
    destination: Path,
    *,
    log_path: Path | None = None,
    timeout: float = 120.0,
) -> Path:
    """Download a file with HTTP Range resume and return its path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    check_disk_space(destination.parent, 64 * 1024 * 1024)
    existing = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "LiMu-Helios/2.1 (dataset pipeline)"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    if log_path is not None:
        append_log(log_path, "download_start", url=url, destination=str(destination), resume_from=existing)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code == 416 and existing > 0:
                    partial.replace(destination)
                    return destination
                if existing > 0 and response.status_code != 206:
                    existing = 0
                response.raise_for_status()
                mode = "ab" if existing > 0 and response.status_code == 206 else "wb"
                with partial.open(mode) as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 256):
                        handle.write(chunk)
    except httpx.HTTPError as exc:
        raise DataError(f"Download failed for {url}: {exc}") from exc
    partial.replace(destination)
    if log_path is not None:
        append_log(
            log_path,
            "download_done",
            url=url,
            destination=str(destination),
            bytes=destination.stat().st_size,
            sha256=sha256_file(destination),
        )
    return destination


def fetch_source(
    source_id: str,
    data_dir: Path,
    *,
    splits: list[str] | None = None,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Download the files of a registered source. Existing complete files are kept."""
    if source_id not in SOURCES:
        raise DataError(f"Unknown source '{source_id}'. Known sources: {', '.join(SOURCES)}.")
    source = SOURCES[source_id]
    log_path = data_dir / "logs" / "downloads.jsonl"
    raw_dir = data_dir / "raw" / source_id
    results: dict[str, dict[str, Any]] = {}
    for split, url in source["files"].items():
        if splits and split not in splits:
            continue
        extension = ".parquet" if source["format"] == "parquet" else ".txt"
        target = raw_dir / f"{split}{extension}"
        if force or not target.is_file() or target.stat().st_size == 0:
            download_resumable(url, target, log_path=log_path)
        results[split] = {
            "path": str(target),
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
            "url": url,
        }
    return results


# ------------------------------------------------------------------ filtering
HEADING_RE = re.compile(r"^\s*=+\s*(.*?)\s*=+\s*$")
HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
REPEAT_RE = re.compile(r"(.)\1{11,}")
WORD_RE = re.compile(r"[A-Za-z]+")
WIKITEXT_TOKENS = ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" @;@ ", ";"), (" @:@ ", ":"))


@dataclass
class FilterStats:
    downloaded_documents: int = 0
    accepted_documents: int = 0
    rejected_documents: int = 0
    accepted_characters: int = 0
    accepted_words: int = 0
    rejected: Counter[str] = field(default_factory=Counter)

    def reject(self, reason: str) -> None:
        self.rejected_documents += 1
        self.rejected[reason] += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "downloaded_documents": self.downloaded_documents,
            "accepted_documents": self.accepted_documents,
            "rejected_documents": self.rejected_documents,
            "accepted_characters": self.accepted_characters,
            "accepted_words": self.accepted_words,
            "rejected_by_reason": dict(self.rejected),
        }


def english_score(text: str) -> dict[str, float]:
    """Heuristic English check: ASCII ratio, non-ASCII ratio and English stopword ratio."""
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return {"ascii_ratio": 0.0, "non_ascii_ratio": 1.0, "stopword_ratio": 0.0}
    ascii_letters = sum(1 for char in letters if ord(char) < 128)
    non_ascii_ratio = 1.0 - (ascii_letters / len(letters))
    words = [word.lower() for word in WORD_RE.findall(text)]
    stopword_ratio = sum(1 for word in words if word in ENGLISH_STOPWORDS) / max(1, len(words))
    return {
        "ascii_ratio": ascii_letters / len(letters),
        "non_ascii_ratio": non_ascii_ratio,
        "stopword_ratio": stopword_ratio,
    }


def is_english(text: str) -> tuple[bool, str]:
    score = english_score(text)
    if score["non_ascii_ratio"] > 0.08:
        return False, "language_not_english"
    if score["ascii_ratio"] < 0.92:
        return False, "language_not_english"
    if score["stopword_ratio"] < 0.15:
        return False, "language_not_english"
    return True, "ok"


def clean_text(text: str) -> str:
    """Normalize and clean one document while keeping readable punctuation and paragraphs."""
    value = unicodedata.normalize("NFC", text)
    value = CONTROL_RE.sub("", value)
    lines: list[str] = []
    for raw_line in value.splitlines():
        line = raw_line.strip()
        heading = HEADING_RE.match(line)
        if heading:
            line = heading.group(1).strip()
        for token, replacement in WIKITEXT_TOKENS:
            line = line.replace(token, replacement)
        line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(line)
    # Collapse more than one blank line and trim.
    output: list[str] = []
    blank = False
    for line in lines:
        if not line:
            if output and not blank:
                output.append("")
            blank = True
            continue
        blank = False
        output.append(line)
    cleaned = "\n".join(output).strip()
    return cleaned.replace("\n\n\n", "\n\n")


def quality_reason(text: str, min_chars: int) -> str | None:
    if len(text) < min_chars:
        return "too_short"
    if len(text) > 200_000:
        return "too_long"
    letters = sum(1 for char in text if char.isalpha())
    if letters / len(text) < 0.55:
        return "low_letter_ratio"
    if REPEAT_RE.search(text):
        return "repeated_characters"
    if text.count("<") > 8 and HTML_TAG_RE.search(text):
        return "html_markup"
    words = WORD_RE.findall(text)
    if len(words) < 15:
        return "too_few_words"
    if sum(len(word) for word in words) / len(words) > 18:
        return "abnormal_word_length"
    upper = sum(1 for char in text if char.isupper())
    if len(text) > 200 and upper / len(text) > 0.35:
        return "excessive_caps"
    if text.count("|") > max(8, len(text) * 0.05):
        return "navigation_or_table"
    # Broken sentences: a line with letters but no sentence punctuation in a long block is suspicious.
    punctuation = sum(1 for char in text if char in ".!?")
    if len(words) > 40 and punctuation == 0:
        return "no_sentence_punctuation"
    return None


def iter_raw_documents(source_id: str, raw_files: dict[str, dict[str, Any]]) -> Iterator[tuple[str, str]]:
    """Yield (split, text) tuples from downloaded raw files without loading everything into RAM."""
    source = SOURCES[source_id]
    for split, info in raw_files.items():
        path = Path(info["path"])
        if source["format"] == "parquet":
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            column = source["column"] or "text"
            for batch in parquet.iter_batches(columns=[column], batch_size=1000):
                for value in batch.column(0).to_pylist():
                    if isinstance(value, str):
                        yield split, value
        else:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                buffer: list[str] = []
                for line in handle:
                    buffer.append(line)
                    if len("".join(buffer)) > 20_000:
                        yield split, "".join(buffer)
                        buffer = []
                if buffer:
                    yield split, "".join(buffer)


def filter_source(
    source_id: str,
    data_dir: Path,
    *,
    min_chars: int = 200,
    limit_documents: int | None = None,
) -> dict[str, Any]:
    """Validate, language-filter, clean and deduplicate downloaded documents.

    Writes cleaned/<source>/<split>.jsonl and a filter summary. Returns the summary.
    """
    raw_files = fetch_source(source_id, data_dir)
    source = SOURCES[source_id]
    log_path = data_dir / "logs" / "pipeline.jsonl"
    cleaned_dir = data_dir / "cleaned" / source_id
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    stats = FilterStats()
    seen_hashes: set[str] = set()
    seen_lines: set[str] = set()
    split_handles: dict[str, Any] = {}
    split_stats: dict[str, Counter[str]] = {}
    try:
        for split, raw_text in iter_raw_documents(source_id, raw_files):
            if limit_documents is not None and stats.downloaded_documents >= limit_documents:
                break
            stats.downloaded_documents += 1
            split_counter = split_stats.setdefault(split, Counter())
            split_counter["downloaded"] += 1
            text = clean_text(raw_text)
            if not text:
                stats.reject("empty")
                split_counter["rejected"] += 1
                continue
            reason = quality_reason(text, min_chars)
            if reason is not None:
                stats.reject(reason)
                split_counter["rejected"] += 1
                continue
            english, language_reason = is_english(text)
            if not english:
                stats.reject(language_reason)
                split_counter["rejected"] += 1
                continue
            digest = hashlib.sha256(" ".join(text.split()).lower().encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                stats.reject("duplicate_document")
                split_counter["rejected"] += 1
                continue
            # Remove paragraphs already seen in earlier documents.
            unique_lines = []
            for line in text.splitlines():
                key = " ".join(line.split()).lower()
                if key and key in seen_lines:
                    continue
                if key:
                    seen_lines.add(key)
                unique_lines.append(line)
            text = "\n".join(unique_lines).strip()
            if len(text) < min_chars:
                stats.reject("duplicate_content")
                split_counter["rejected"] += 1
                continue
            seen_hashes.add(digest)
            if split not in split_handles:
                split_handles[split] = (cleaned_dir / f"{split}.jsonl").open("w", encoding="utf-8")
            record = {
                "id": f"{source_id}-{split}-{stats.accepted_documents}",
                "source": source_id,
                "split": split,
                "license": source["license"],
                "language": "en",
                "sha256": digest,
                "characters": len(text),
                "text": text,
            }
            split_handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            stats.accepted_documents += 1
            split_counter["accepted"] += 1
            stats.accepted_characters += len(text)
            stats.accepted_words += len(WORD_RE.findall(text))
    finally:
        for handle in split_handles.values():
            handle.close()
    summary = {
        "source": source_id,
        "title": source["title"],
        "homepage": source["homepage"],
        "license": source["license"],
        "language": source["language"],
        "collected_at": now_iso(),
        "processed_at": now_iso(),
        "min_chars": min_chars,
        "stats": stats.to_dict(),
        "splits": {split: dict(counter) for split, counter in split_stats.items()},
        "raw_files": raw_files,
        "cleaned_files": {
            split: {
                "path": str(cleaned_dir / f"{split}.jsonl"),
                "bytes": (cleaned_dir / f"{split}.jsonl").stat().st_size,
            }
            for split in split_handles
        },
        "filter_method": {
            "language": "heuristic: ASCII letter ratio >= 0.92, non-ASCII ratio <= 0.08, English stopword ratio >= 0.15",
            "dedup": "sha256 of normalized document text plus paragraph-level line dedup",
            "quality": "length, letter ratio, repeated characters, HTML, word length, caps, table/navigation, punctuation",
        },
    }
    (cleaned_dir / "filter_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_log(log_path, "filter_done", source=source_id, **stats.to_dict())
    return summary


# ----------------------------------------------------------------- tokenizing
SPLIT_ALIASES = {"validation": "val", "valid": "val", "train": "train", "test": "test"}


@dataclass
class TokenizeStats:
    documents_seen: int = 0
    documents_added: int = 0
    documents_skipped: int = 0
    tokens_added: int = 0
    characters_added: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents_seen": self.documents_seen,
            "documents_added": self.documents_added,
            "documents_skipped": self.documents_skipped,
            "tokens_added": self.tokens_added,
            "characters_added": self.characters_added,
        }


def tokenize_dataset(
    cleaned_sources: list[str],
    data_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    *,
    version: str | None = None,
    incremental: bool = True,
) -> dict[str, Any]:
    """Tokenize cleaned documents into uint16/uint32 shards with a versioned manifest."""
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    use_uint16 = tokenizer.vocab_size <= 65535

    def factory() -> Any:
        return array("H" if use_uint16 else "I")

    dtype_name = "uint16" if use_uint16 else "uint32"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if incremental and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("tokenizer_sha256") and manifest["tokenizer_sha256"] != sha256_file(tokenizer_path):
            raise DataError("Tokenizer changed; incremental tokenization would mix vocabularies. Use a new output dir.")
        if manifest.get("dtype") and manifest["dtype"] != dtype_name:
            raise DataError("Token dtype changed; use a new output dir.")
    known_documents: set[str] = set(manifest.get("document_hashes", []))
    splits: dict[str, dict[str, Any]] = manifest.get("splits", {})
    for split in ("train", "val", "test"):
        splits.setdefault(split, {"file": f"{split}.bin", "documents": 0, "tokens": 0, "characters": 0, "sha256": None})
    source_records: dict[str, Any] = manifest.get("sources", {})
    total_stats = TokenizeStats()
    handles: dict[str, Any] = {}
    pending: dict[str, Any] = {split: factory() for split in ("train", "val", "test")}

    def flush(split: str) -> None:
        buffer = pending[split]
        if not buffer:
            return
        if split not in handles:
            handles[split] = (output_dir / splits[split]["file"]).open("ab" if incremental else "wb")
        handles[split].write(buffer.tobytes())
        buffer = factory()
        pending[split] = buffer

    if not incremental:
        for split in ("train", "val", "test"):
            splits[split] = {"file": f"{split}.bin", "documents": 0, "tokens": 0, "characters": 0, "sha256": None}
        known_documents = set()

    try:
        for source_id in cleaned_sources:
            cleaned_dir = data_dir / "cleaned" / source_id
            summary_path = cleaned_dir / "filter_summary.json"
            if not summary_path.is_file():
                raise DataError(f"Cleaned data not found for source '{source_id}'. Run filter first.")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            source_stats: dict[str, Any] = {"documents_added": 0, "tokens_added": 0, "files_sha256": {}}
            for jsonl_path in sorted(cleaned_dir.glob("*.jsonl")):
                split = SPLIT_ALIASES.get(jsonl_path.stem, jsonl_path.stem)
                if split not in splits:
                    continue
                file_digest = sha256_file(jsonl_path)
                source_stats["files_sha256"][jsonl_path.name] = file_digest
                with jsonl_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        total_stats.documents_seen += 1
                        digest = str(record.get("sha256", ""))
                        if incremental and digest in known_documents:
                            total_stats.documents_skipped += 1
                            continue
                        text = str(record["text"])
                        token_ids = tokenizer.encode(text)
                        if not token_ids:
                            continue
                        pending[split].extend(token_ids)
                        pending[split].append(tokenizer.eos_id)
                        known_documents.add(digest)
                        added = len(token_ids) + 1
                        splits[split]["documents"] += 1
                        splits[split]["tokens"] += added
                        splits[split]["characters"] += len(text)
                        total_stats.documents_added += 1
                        total_stats.tokens_added += added
                        total_stats.characters_added += len(text)
                        source_stats["documents_added"] += 1
                        source_stats["tokens_added"] += added
                        if len(pending[split]) >= 1_000_000:
                            flush(split)
                        if total_stats.documents_added % 5000 == 0:
                            print(
                                f"  tokenized {total_stats.documents_added} documents, {total_stats.tokens_added} tokens",
                                flush=True,
                            )
            source_records[source_id] = {
                "title": summary["title"],
                "homepage": summary["homepage"],
                "license": summary["license"],
                "language": summary["language"],
                "collected_at": summary["collected_at"],
                "processed_at": now_iso(),
                "filter_stats": summary["stats"],
                "tokenize": source_stats,
            }
        for split in ("train", "val", "test"):
            flush(split)
    finally:
        for handle in handles.values():
            handle.close()

    # When not incremental, the earlier bin files were replaced; drop stale files from splits without handles.
    for split in ("train", "val", "test"):
        file_path = output_dir / splits[split]["file"]
        if not file_path.exists():
            file_path.write_bytes(b"")
        splits[split]["sha256"] = sha256_file(file_path) if splits[split]["tokens"] > 0 else None
        splits[split]["bytes"] = file_path.stat().st_size if file_path.exists() else 0
    version = version or manifest.get("version") or "helios-en-v1"
    all_sources = sorted(set(manifest.get("sources", {})) | set(cleaned_sources))
    manifest = {
        "format": "helios-token-shards",
        "version": version,
        "updated_at": now_iso(),
        "language": "en",
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": sha256_file(tokenizer_path),
            "vocab_size": tokenizer.vocab_size,
            "type": "helios-byte-bpe",
        },
        "dtype": dtype_name,
        "splits": splits,
        "total_tokens": sum(int(split["tokens"]) for split in splits.values()),
        "total_documents": sum(int(split["documents"]) for split in splits.values()),
        "total_characters": sum(int(split["characters"]) for split in splits.values()),
        "sources": source_records,
        "source_ids": all_sources,
        "document_hashes": sorted(known_documents),
        "last_run": total_stats.to_dict(),
        "notes": "Tokens are stored as flat little-endian arrays. Documents are separated by the <|endoftext|> token id.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    append_log(data_dir / "logs" / "pipeline.jsonl", "tokenize_done", version=version, **total_stats.to_dict())
    return manifest


# ---------------------------------------------------------------- instruction
def prepare_instruction_data(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tokenizer_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Tokenize User/Assistant instruction examples with Helios special tokens."""
    from helios_lm.tokenizer import format_chat_example

    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    use_uint16 = tokenizer.vocab_size <= 65535
    dtype_name = "uint16" if use_uint16 else "uint32"
    for split, records in (("train", train_records), ("val", val_records)):
        tokens = array("H" if use_uint16 else "I")
        documents = 0
        for record in records:
            messages = record.get("messages")
            if isinstance(messages, list):
                user_parts = [str(message.get("content", "")) for message in messages if message.get("role") == "user"]
                assistant_parts = [
                    str(message.get("content", "")) for message in messages if message.get("role") == "assistant"
                ]
                instruction = "\n".join(user_parts).strip()
                extra_input = ""
                output = "\n".join(assistant_parts).strip()
            else:
                instruction = str(record.get("instruction", "")).strip()
                extra_input = str(record.get("input", "")).strip()
                output = str(record.get("output", "")).strip()
            if not instruction or not output:
                continue
            user_message = instruction + ("\n" + extra_input if extra_input else "")
            text = format_chat_example(user_message, output)
            ids = tokenizer.encode(text)
            if not ids:
                continue
            tokens.extend(ids)
            documents += 1
        (output_dir / f"{split}.bin").write_bytes(tokens.tobytes())
        print(f"  instruction {split}: {documents} documents, {len(tokens)} tokens", flush=True)
    manifest = {
        "format": "helios-instruction-shards",
        "updated_at": now_iso(),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "dtype": dtype_name,
        "splits": {
            split: {
                "file": f"{split}.bin",
                "tokens": (output_dir / f"{split}.bin").stat().st_size // (2 if use_uint16 else 4),
            }
            for split in ("train", "val")
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------ CLI
def _default_data_dir() -> Path:
    return Path("data/helios")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Helios English dataset pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser("fetch", help="Download registered sources.")
    fetch.add_argument("--source", default="wikitext2", choices=sorted(SOURCES))
    fetch.add_argument("--data-dir", default=str(_default_data_dir()))
    fetch.add_argument("--force", action="store_true")

    filt = subparsers.add_parser("filter", help="Validate, language-filter, clean and deduplicate.")
    filt.add_argument("--source", default="wikitext2", choices=sorted(SOURCES))
    filt.add_argument("--data-dir", default=str(_default_data_dir()))
    filt.add_argument("--min-chars", type=int, default=200)
    filt.add_argument("--limit-documents", type=int, default=None)

    tok = subparsers.add_parser("tokenize", help="Tokenize cleaned sources into binary shards.")
    tok.add_argument("--source", action="append", dest="sources", default=None)
    tok.add_argument("--data-dir", default=str(_default_data_dir()))
    tok.add_argument("--tokenizer", default="models/helios/tokenizer.json")
    tok.add_argument("--out", default="data/helios/processed/helios-en-v1")
    tok.add_argument("--version", default=None)
    tok.add_argument("--no-incremental", action="store_true")

    sft = subparsers.add_parser("prepare-sft", help="Tokenize JSONL instruction data with Helios chat tokens.")
    sft.add_argument("--train", required=True, help="Training JSONL with messages or instruction/output records.")
    sft.add_argument("--validation", required=True, help="Validation JSONL.")
    sft.add_argument("--tokenizer", default="models/helios/tokenizer.json")
    sft.add_argument("--out", default="data/helios/processed/sft-sample")
    sft.add_argument("--data-dir", default=str(_default_data_dir()))

    subparsers.add_parser("sources", help="Show the registered sources and licenses.")

    args = parser.parse_args(argv)
    data_dir = Path(args.data_dir)
    try:
        if args.command == "sources":
            for source_id, source in SOURCES.items():
                print(f"{source_id}: {source['title']}")
                print(f"  page: {source['homepage']}")
                print(f"  license: {source['license']}")
                print(f"  language: {source['language']}")
            return 0
        if args.command == "fetch":
            files = fetch_source(args.source, data_dir, force=args.force)
            for split, info in files.items():
                print(f"{split}: {info['path']} ({human_bytes(info['bytes'])}, sha256 {info['sha256']})")
            return 0
        if args.command == "filter":
            summary = filter_source(
                args.source, data_dir, min_chars=args.min_chars, limit_documents=args.limit_documents
            )
            print(json.dumps(summary["stats"], indent=2))
            print("cleaned files:", list(summary["cleaned_files"]))
            return 0
        if args.command == "prepare-sft":

            def read_jsonl(path: Path) -> list[dict[str, Any]]:
                records = []
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if line:
                            records.append(json.loads(line))
                return records

            sft_manifest = prepare_instruction_data(
                read_jsonl(Path(args.train)),
                read_jsonl(Path(args.validation)),
                Path(args.tokenizer),
                Path(args.out),
            )
            print(json.dumps(sft_manifest["splits"], indent=2))
            return 0
        if args.command == "tokenize":
            sources = args.sources or ["wikitext2"]
            manifest = tokenize_dataset(
                sources,
                data_dir,
                Path(args.tokenizer),
                Path(args.out),
                version=args.version,
                incremental=not args.no_incremental,
            )
            print(
                f"version {manifest['version']}: {manifest['total_documents']} documents, "
                f"{manifest['total_tokens']} tokens, {human_bytes(manifest['total_characters'])} text"
            )
            for split, info in manifest["splits"].items():
                print(f"  {split}: {info['documents']} documents, {info['tokens']} tokens")
            return 0
    except (DataError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
