"""Hybrid ranking for semantic and keyword retrieval candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol


class CandidateLike(Protocol):
    chunk_id: int
    semantic_score: float | None
    keyword_score: float | None


@dataclass
class SearchResult:
    chunk_id: int
    doc_id: int | str
    title: str
    text: str
    source_name: str
    url: str
    license: str
    category: str
    language: str
    publication_date: str | None
    import_date: str
    score: float
    semantic_score: float
    keyword_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hybrid_rank(
    semantic_candidates: list[Any],
    keyword_candidates: list[Any],
    *,
    top_k: int = 5,
    semantic_weight: float = 0.65,
    keyword_weight: float = 0.35,
    min_score: float = 0.0,
) -> list[SearchResult]:
    """Combine semantic similarity and FTS keyword ranks into one score.

    Semantic scores are min-max normalized over the candidate set. Keyword
    scores use 1/(rank+1), so the best keyword match scores 1.0. Missing scores
    count as zero. The two weights are normalized to sum to one.
    """
    if top_k < 1:
        return []
    weight_sum = semantic_weight + keyword_weight
    if weight_sum <= 0:
        semantic_weight, keyword_weight, weight_sum = 0.5, 0.5, 1.0
    semantic_weight /= weight_sum
    keyword_weight /= weight_sum

    merged: dict[int, dict[str, Any]] = {}
    semantic_raw: dict[int, float] = {}
    for candidate in semantic_candidates:
        raw = float(candidate.semantic_score or 0.0)
        semantic_raw[int(candidate.chunk_id)] = raw
        merged[int(candidate.chunk_id)] = {
            "candidate": candidate,
            "semantic_raw": raw,
            "keyword_raw": 0.0,
        }
    for rank, candidate in enumerate(keyword_candidates):
        chunk_id = int(candidate.chunk_id)
        keyword_score = 1.0 / (rank + 1.0)
        if chunk_id not in merged:
            merged[chunk_id] = {"candidate": candidate, "semantic_raw": None, "keyword_raw": keyword_score}
        else:
            merged[chunk_id]["keyword_raw"] = keyword_score

    semantic_values = [value for value in semantic_raw.values()]
    if semantic_values:
        low, high = min(semantic_values), max(semantic_values)
        spread = high - low
    else:
        low = high = spread = 0.0

    results: list[SearchResult] = []
    for item in merged.values():
        candidate = item["candidate"]
        raw = item["semantic_raw"]
        if raw is None:
            semantic_norm = 0.0
        elif spread > 1e-6:
            semantic_norm = (raw - low) / spread
        else:
            semantic_norm = max(0.0, min(1.0, raw))
        keyword_norm = float(item["keyword_raw"])
        score = semantic_weight * semantic_norm + keyword_weight * keyword_norm
        if score < min_score:
            continue
        results.append(
            SearchResult(
                chunk_id=int(candidate.chunk_id),
                doc_id=candidate.doc_id,
                title=candidate.title,
                text=candidate.text,
                source_name=candidate.source_name,
                url=candidate.url,
                license=candidate.license,
                category=candidate.category,
                language=candidate.language,
                publication_date=candidate.publication_date,
                import_date=candidate.import_date,
                score=round(score, 6),
                semantic_score=round(semantic_norm, 6),
                keyword_score=round(keyword_norm, 6),
            )
        )
    results.sort(key=lambda hit: (-hit.score, -hit.semantic_score, hit.chunk_id))
    return results[:top_k]
