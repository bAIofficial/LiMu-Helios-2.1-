"""Performance metrics recorded from real measured operations."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass
class GenerationRecord:
    timestamp: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    tokens_per_second: float
    token_source: str
    first_token_seconds: float | None
    context_chars: int
    retrieval_seconds: float | None


class PerformanceTracker:
    """In-memory metrics only. Speeds are measured, never estimated."""

    def __init__(self, history_size: int = 50) -> None:
        self.model_load_seconds: float | None = None
        self.last_generation: GenerationRecord | None = None
        self.last_retrieval_seconds: float | None = None
        self.history: deque[GenerationRecord] = deque(maxlen=history_size)

    def record_model_load(self, seconds: float | None) -> None:
        self.model_load_seconds = seconds

    def record_retrieval(self, seconds: float | None) -> None:
        if seconds is not None:
            self.last_retrieval_seconds = seconds

    def record_generation(
        self,
        *,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        seconds: float,
        tokens_per_second: float,
        token_source: str,
        first_token_seconds: float | None,
        context_chars: int,
        retrieval_seconds: float | None,
    ) -> GenerationRecord:
        record = GenerationRecord(
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            model_id=model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            seconds=round(seconds, 4),
            tokens_per_second=round(tokens_per_second, 2),
            token_source=token_source,
            first_token_seconds=round(first_token_seconds, 4) if first_token_seconds is not None else None,
            context_chars=context_chars,
            retrieval_seconds=round(retrieval_seconds, 4) if retrieval_seconds is not None else None,
        )
        self.last_generation = record
        self.history.append(record)
        return record

    def snapshot(self) -> dict[str, Any]:
        return {
            "model_load_seconds": self.model_load_seconds,
            "last_generation": asdict(self.last_generation) if self.last_generation else None,
            "last_retrieval_seconds": self.last_retrieval_seconds,
            "recorded_generations": len(self.history),
        }
