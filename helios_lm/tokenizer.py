"""Helios byte-level BPE tokenizer, trained on the English training corpus.

The tokenizer starts from raw UTF-8 bytes and learns merges on word-like
chunks. It has no dependency on any pretrained tokenizer. Special tokens are
reserved for padding, document ends and the simple User/Assistant chat format.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPECIAL_TOKENS: tuple[str, ...] = ("<|pad|>", "<|endoftext|>", "<|user|>", "<|assistant|>")
SPECIAL_IDS: dict[str, int] = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
BASE_VOCAB_SIZE = BYTE_OFFSET + 256
SPLIT_RE = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


class TokenizerError(ValueError):
    """Raised for invalid tokenizer files or input."""


@dataclass
class TokenizerTrainingResult:
    vocab_size: int
    base_bytes: int
    merges: int
    unique_chunks: int
    training_characters: int
    training_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "base_bytes": self.base_bytes,
            "merges": self.merges,
            "unique_chunks": self.unique_chunks,
            "training_characters": self.training_characters,
            "training_tokens": self.training_tokens,
        }


class ByteBPETokenizer:
    """Byte-level BPE tokenizer with Helios special tokens."""

    def __init__(self) -> None:
        # token id -> bytes (None for special tokens)
        self.id_to_bytes: list[bytes | None] = []
        self.merges: list[tuple[int, int]] = []
        self.merge_to_id: dict[tuple[int, int], int] = {}
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.metadata: dict[str, Any] = {}
        self._init_base()

    def _init_base(self) -> None:
        self.id_to_bytes = [None] * BASE_VOCAB_SIZE
        for index in range(256):
            self.id_to_bytes[BYTE_OFFSET + index] = bytes([index])
        self.merges = []
        self.merge_to_id = {}
        self.merge_ranks = {}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_bytes)

    @property
    def pad_id(self) -> int:
        return SPECIAL_IDS["<|pad|>"]

    @property
    def eos_id(self) -> int:
        return SPECIAL_IDS["<|endoftext|>"]

    @property
    def user_id(self) -> int:
        return SPECIAL_IDS["<|user|>"]

    @property
    def assistant_id(self) -> int:
        return SPECIAL_IDS["<|assistant|>"]

    @property
    def special_ids(self) -> list[int]:
        return list(range(len(SPECIAL_TOKENS)))

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int, *, sample_characters: int | None = None) -> TokenizerTrainingResult:
        """Learn BPE merges from English text. Returns real training statistics."""
        if vocab_size < BASE_VOCAB_SIZE + 8:
            raise TokenizerError(f"vocab_size must be at least {BASE_VOCAB_SIZE + 8}.")
        sample = text[:sample_characters] if sample_characters is not None else text
        sample = unicodedata.normalize("NFC", sample)
        chunks = Counter(SPLIT_RE.findall(sample))
        words: list[list[int]] = []
        freqs: list[int] = []
        for chunk, frequency in chunks.items():
            ids = [BYTE_OFFSET + byte for byte in chunk.encode("utf-8")]
            words.append(ids)
            freqs.append(frequency)
        self._init_base()
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for word_index, ids in enumerate(words):
            frequency = freqs[word_index]
            for index in range(len(ids) - 1):
                pair = (ids[index], ids[index + 1])
                pair_counts[pair] += frequency
                pair_words[pair].add(word_index)

        training_tokens = int(sum(freqs))
        while self.vocab_size < vocab_size and pair_counts:
            best_pair = min(pair_counts, key=lambda pair: (-pair_counts[pair], pair))
            if pair_counts[best_pair] < 2:
                break
            new_id = self.vocab_size
            first, second = best_pair
            self.merges.append((first, second))
            self.merge_to_id[(first, second)] = new_id
            self.merge_ranks[(first, second)] = len(self.merges) - 1
            self.id_to_bytes.append(self.id_to_bytes[first] + self.id_to_bytes[second])  # type: ignore[operator]

            affected = list(pair_words.get(best_pair, ()))
            for word_index in affected:
                ids = words[word_index]
                frequency = freqs[word_index]
                old_pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
                for pair in old_pairs:
                    pair_counts[pair] -= frequency
                    if pair_counts[pair] <= 0:
                        pair_counts.pop(pair, None)
                        pair_words.pop(pair, None)
                    else:
                        pair_words[pair].discard(word_index)
                merged: list[int] = []
                index = 0
                while index < len(ids):
                    if index + 1 < len(ids) and ids[index] == first and ids[index + 1] == second:
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(ids[index])
                        index += 1
                words[word_index] = merged
                for index in range(len(merged) - 1):
                    pair = (merged[index], merged[index + 1])
                    pair_counts[pair] += frequency
                    pair_words[pair].add(word_index)

        result = TokenizerTrainingResult(
            vocab_size=self.vocab_size,
            base_bytes=256,
            merges=len(self.merges),
            unique_chunks=len(words),
            training_characters=len(sample),
            training_tokens=training_tokens,
        )
        self.metadata = {
            "type": "helios-byte-bpe",
            "version": 1,
            "special_tokens": list(SPECIAL_TOKENS),
            "trained_on_characters": len(sample),
            "unique_chunks": len(words),
            "training_tokens": training_tokens,
        }
        return result

    # -------------------------------------------------------------- serialize
    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "special_tokens": list(SPECIAL_TOKENS),
            "merges": [[first, second] for first, second in self.merges],
            "vocab_size": self.vocab_size,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"Cannot read tokenizer file {source}: {exc}") from exc
        if data.get("special_tokens") != list(SPECIAL_TOKENS):
            raise TokenizerError("Tokenizer special tokens do not match this Helios version.")
        tokenizer = cls()
        tokenizer.metadata = dict(data.get("metadata", {}))
        for first, second in data.get("merges", []):
            first_id, second_id = int(first), int(second)
            new_id = tokenizer.vocab_size
            tokenizer.merges.append((first_id, second_id))
            tokenizer.merge_to_id[(first_id, second_id)] = new_id
            tokenizer.merge_ranks[(first_id, second_id)] = len(tokenizer.merges) - 1
            first_bytes = tokenizer.id_to_bytes[first_id]
            second_bytes = tokenizer.id_to_bytes[second_id]
            if first_bytes is None or second_bytes is None:
                raise TokenizerError("Tokenizer merge refers to a special token.")
            tokenizer.id_to_bytes.append(first_bytes + second_bytes)
        return tokenizer

    # ------------------------------------------------------------------ encode
    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = [BYTE_OFFSET + byte for byte in chunk_bytes]
        if len(ids) < 2:
            return ids
        while len(ids) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for index in range(len(ids) - 1):
                pair = (ids[index], ids[index + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            new_id = self.merge_to_id[best_pair]
            first, second = best_pair
            merged: list[int] = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and ids[index] == first and ids[index + 1] == second:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids. Literal special tokens in the text are recognized."""
        if not text:
            return []
        tokens: list[int] = []
        position = 0
        special_pattern = "|".join(re.escape(token) for token in SPECIAL_TOKENS)
        for match in re.finditer(special_pattern, text):
            segment = text[position : match.start()]
            tokens.extend(self._encode_plain(segment))
            tokens.append(SPECIAL_IDS[match.group(0)])
            position = match.end()
        tokens.extend(self._encode_plain(text[position:]))
        return tokens

    def _encode_plain(self, text: str) -> list[int]:
        tokens: list[int] = []
        if not text:
            return tokens
        normalized = unicodedata.normalize("NFC", text)
        for chunk in SPLIT_RE.findall(normalized):
            tokens.extend(self._encode_chunk(chunk.encode("utf-8")))
        return tokens

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        pieces: list[bytes] = []
        for raw_id in ids:
            token_id = int(raw_id)
            if token_id < 0 or token_id >= self.vocab_size:
                raise TokenizerError(f"Token id {token_id} is outside the vocabulary (0..{self.vocab_size - 1}).")
            data = self.id_to_bytes[token_id]
            if data is None:
                if not skip_special_tokens:
                    pieces.append(SPECIAL_TOKENS[token_id].encode("utf-8"))
                continue
            pieces.append(data)
        return b"".join(pieces).decode("utf-8", errors="replace")

    def decode_one(self, token_id: int) -> str:
        return self.decode([token_id], skip_special_tokens=True)


def format_chat_prompt(user_message: str, *, system: str | None = None) -> str:
    """Build a plain prompt using Helios special tokens for instruction tuning."""
    parts: list[str] = []
    if system:
        parts.append(f"<|user|>Instructions: {system.strip()}\n{user_message.strip()}<|assistant|>")
    else:
        parts.append(f"<|user|>{user_message.strip()}<|assistant|>")
    return "".join(parts)


def format_chat_example(user_message: str, assistant_reply: str, *, system: str | None = None) -> str:
    return format_chat_prompt(user_message, system=system) + assistant_reply.strip() + "<|endoftext|>"


def train_tokenizer_file(
    corpus_path: str | Path,
    output_path: str | Path,
    *,
    vocab_size: int = 2048,
    sample_characters: int | None = 1_000_000,
) -> TokenizerTrainingResult:
    source = Path(corpus_path)
    if source.suffix.lower() == ".jsonl":
        documents: list[str] = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                text_value = record.get("text", "")
                if isinstance(text_value, str) and text_value:
                    documents.append(text_value)
        text = "\n\n".join(documents)
    else:
        text = source.read_text(encoding="utf-8")
    tokenizer = ByteBPETokenizer()
    result = tokenizer.train(text, vocab_size, sample_characters=sample_characters)
    tokenizer.save(output_path)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the Helios byte-level BPE tokenizer on an English corpus.")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--sample-characters", type=int, default=1_000_000)
    args = parser.parse_args()
    result = train_tokenizer_file(
        args.corpus, args.output, vocab_size=args.vocab_size, sample_characters=args.sample_characters
    )
    print(json.dumps(result.to_dict(), indent=2))
