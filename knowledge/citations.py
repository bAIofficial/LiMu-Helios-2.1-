"""Source references and citation formatting."""

from __future__ import annotations

import re
from typing import Any

from knowledge.ranking import SearchResult

_CITATION_RE = re.compile(r"\[S(\d+)\]")


def build_sources(results: list[SearchResult], max_preview_chars: int = 240) -> list[dict[str, Any]]:
    """Create stable [S1], [S2], ... references for retrieved results."""
    sources: list[dict[str, Any]] = []
    for index, result in enumerate(results, start=1):
        preview = " ".join(result.text.split())
        if len(preview) > max_preview_chars:
            preview = preview[: max_preview_chars - 3].rstrip() + "..."
        sources.append(
            {
                "citation_id": f"S{index}",
                "chunk_id": result.chunk_id,
                "doc_id": result.doc_id,
                "title": result.title,
                "source": result.source_name,
                "url": result.url,
                "license": result.license,
                "category": result.category,
                "publication_date": result.publication_date,
                "import_date": result.import_date,
                "score": result.score,
                "snippet": preview,
            }
        )
    return sources


def source_url_label(source: dict[str, Any]) -> str:
    url = str(source.get("url") or "").strip()
    return url if url else "local document (no URL)"


def format_source_lines(sources: list[dict[str, Any]], *, show_preview: bool = False) -> list[str]:
    lines: list[str] = []
    for source in sources:
        label = source.get("citation_id", "S?")
        lines.append(
            f"[{label}] {source.get('title', 'Untitled')} | {source.get('source', 'Unknown source')} | "
            f"{source_url_label(source)} | License: {source.get('license', 'Unknown')} | score {float(source.get('score', 0.0)):.3f}"
        )
        if show_preview and source.get("snippet"):
            lines.append(f"      {source['snippet']}")
    return lines


def extract_citations(text: str) -> list[str]:
    """Return unique citation ids (for example 'S1') in order of first use."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.finditer(text):
        citation = f"S{int(match.group(1))}"
        if citation not in seen:
            seen.add(citation)
            ordered.append(citation)
    return ordered


def citation_metrics(answer: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Report citation usage and whether every cited source exists in context."""
    valid_ids = {str(source.get("citation_id", "")) for source in sources}
    cited = extract_citations(answer)
    invalid = [citation for citation in cited if citation not in valid_ids]
    return {
        "cited": cited,
        "invalid": invalid,
        "has_citation": bool(cited),
        "all_citations_valid": not invalid,
        "source_count": len(sources),
    }
