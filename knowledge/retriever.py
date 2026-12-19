"""Hybrid retrieval and grounded-context construction."""

from __future__ import annotations

import time
from typing import Any

from core.configuration import UIConfig
from core.logging import get_logger
from knowledge.citations import build_sources
from knowledge.embeddings import EmbeddingProvider
from knowledge.ranking import SearchResult, hybrid_rank
from knowledge.vector_store import KnowledgeStore

log = get_logger("knowledge.retriever")


class Retriever:
    """Runs semantic + keyword search and prepares citable context blocks."""

    def __init__(
        self,
        store: KnowledgeStore,
        embeddings: EmbeddingProvider,
        retrieval_config: Any,
        ui_config: UIConfig | None = None,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.config = retrieval_config
        self.ui = ui_config
        self.last_latency_seconds: float | None = None
        self.last_results: list[SearchResult] = []
        self.last_semantic_candidates = 0
        self.last_keyword_candidates = 0
        self.last_error: str | None = None

    def search(self, query: str) -> list[SearchResult]:
        self.last_error = None
        self.last_results = []
        self.last_latency_seconds = None
        if not self.config.enabled or not query.strip() or self.store.chunk_count() == 0:
            return []
        started = time.perf_counter()
        try:
            query_vector = self.embeddings.embed_query(query)
            semantic = self.store.semantic_search(query_vector, self.config.candidate_k)
            keyword = self.store.keyword_search(query, self.config.candidate_k)
            results = hybrid_rank(
                semantic,
                keyword,
                top_k=self.config.top_k,
                semantic_weight=self.config.semantic_weight,
                keyword_weight=self.config.keyword_weight,
                min_score=self.config.min_score,
            )
        except Exception as exc:
            self.last_error = str(exc)
            log.warning("Retrieval failed: %s", exc)
            return []
        self.last_latency_seconds = time.perf_counter() - started
        self.last_semantic_candidates = len(semantic)
        self.last_keyword_candidates = len(keyword)
        self.last_results = results
        return results

    def build_context(
        self, results: list[SearchResult], *, max_chars: int | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        """Build a size-limited context block and matching source list.

        Only results that fit in the context are included, so every [S#] label
        refers to a real source that was passed to the model.
        """
        budget = max_chars or self.config.max_context_chars
        preview_chars = self.ui.max_source_preview_chars if self.ui else 240
        included: list[SearchResult] = []
        blocks: list[str] = []
        used_chars = 0
        for result in results:
            label = f"S{len(included) + 1}"
            header = (
                f"[{label}] Title: {result.title}\n"
                f"Source: {result.source_name} | License: {result.license} | "
                f"URL: {result.url or 'local document (no URL)'}"
            )
            if result.publication_date:
                header += f" | Published: {result.publication_date}"
            header += "\nPassage:\n"
            remaining = budget - used_chars - len(header) - 2
            if remaining < 180 and included:
                break
            body = result.text.strip()
            if len(body) > max(remaining, 180):
                clipped = body[: max(remaining, 180)]
                cut = clipped.rfind(" ")
                if cut > 120:
                    clipped = clipped[:cut]
                body = clipped.rstrip() + " ..."
            block = header + body + "\n\n"
            if used_chars + len(block) > budget and included:
                break
            blocks.append(block)
            used_chars += len(block)
            included.append(result)
        context = "".join(blocks).strip()
        sources = build_sources(included, max_preview_chars=preview_chars)
        return context, sources
