"""Local text embeddings through fastembed (ONNX, CPU)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be generated."""


class EmbeddingProvider(Protocol):
    model_name: str
    dimension: int

    def embed_passages(self, texts: Sequence[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm <= 0 or not np.isfinite(norm):
        raise EmbeddingError("Embedding model returned an empty or invalid vector.")
    return array / norm


class FastEmbedEmbeddings:
    """Lazy wrapper around fastembed's TextEmbedding.

    The ONNX model is downloaded on first use and cached under cache_dir.
    After that, embeddings run fully offline on the CPU.
    """

    def __init__(self, model_name: str, cache_dir: Path, *, batch_size: int = 32, dimension: int | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.batch_size = max(1, int(batch_size))
        self.dimension = int(dimension or 384)
        self._model: object | None = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # pragma: no cover - dependency is in requirements
                raise EmbeddingError("fastembed is not installed. Run: pip install -r requirements.txt") from exc
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._model = TextEmbedding(model_name=self.model_name, cache_dir=str(self.cache_dir))
            except Exception as exc:
                raise EmbeddingError(
                    f"Cannot load embedding model '{self.model_name}'. The first use needs internet access "
                    f"to download the model into {self.cache_dir}. Original error: {exc}"
                ) from exc
            return self._model

    def warm_up(self) -> None:
        """Load the model (and download it if missing) without embedding text."""
        self._ensure_model()

    def embed_passages(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        model = self._ensure_model()
        try:
            vectors = list(model.passage_embed(list(texts), batch_size=self.batch_size))  # type: ignore[attr-defined]
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        result = [_normalize(vector) for vector in vectors]
        if result and result[0].shape[0] != self.dimension:
            raise EmbeddingError(
                f"Embedding model '{self.model_name}' returned dimension {result[0].shape[0]}, "
                f"but configuration expects {self.dimension}."
            )
        return result

    def embed_query(self, text: str) -> np.ndarray:
        if not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        model = self._ensure_model()
        try:
            vector = next(iter(model.query_embed([text])))  # type: ignore[attr-defined]
        except Exception as exc:
            raise EmbeddingError(f"Query embedding failed: {exc}") from exc
        normalized = _normalize(vector)
        if normalized.shape[0] != self.dimension:
            raise EmbeddingError(
                f"Embedding model '{self.model_name}' returned dimension {normalized.shape[0]}, "
                f"but configuration expects {self.dimension}."
            )
        return normalized
