"""Document cleaning, chunking and ingestion into the local knowledge store."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.configuration import AppConfig
from core.logging import get_logger
from knowledge.document_loader import (
    DEFAULT_LICENSE,
    DocumentLoadError,
    LoadedDocument,
    fetch_url_document,
    load_path,
)
from knowledge.embeddings import EmbeddingProvider
from knowledge.vector_store import DocumentRecord, KnowledgeStore

log = get_logger("knowledge.ingestion")
MIN_DOCUMENT_CHARS = 20

_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
_SPACE_RE = re.compile(r"[ \t\f\v]+")


class IngestionError(RuntimeError):
    """Raised when a document cannot be ingested."""


@dataclass
class IngestResult:
    status: str
    title: str
    doc_id: str | None = None
    chunks: int = 0
    message: str = ""
    source: str = ""

    @property
    def ok(self) -> bool:
        return self.status in {"ingested", "duplicate"}


@dataclass
class IngestBatch:
    results: list[IngestResult] = field(default_factory=list)

    @property
    def ingested(self) -> int:
        return sum(1 for result in self.results if result.status == "ingested")

    @property
    def duplicates(self) -> int:
        return sum(1 for result in self.results if result.status == "duplicate")

    @property
    def failed(self) -> int:
        return sum(1 for result in self.results if result.status == "failed")

    @property
    def chunks(self) -> int:
        return sum(result.chunks for result in self.results)


def clean_text(text: str) -> str:
    """Normalize text without removing meaning or code indentation."""
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        filtered = "".join(ch for ch in line if ch == "\t" or ord(ch) >= 32)
        cleaned_lines.append(_SPACE_RE.sub(" ", filtered).rstrip())
    cleaned = "\n".join(cleaned_lines)
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split cleaned text into overlapping chunks, preferring natural boundaries."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if chunk_size < 100 or overlap < 0 or overlap >= chunk_size:
        raise IngestionError("chunk_size must be >= 100 and overlap must be smaller than chunk_size.")
    if len(cleaned) <= chunk_size:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        hard_end = min(start + chunk_size, length)
        end = hard_end
        if hard_end < length:
            window_start = start + chunk_size // 2
            for separator in ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "):
                boundary = cleaned.rfind(separator, window_start, hard_end)
                if boundary != -1:
                    end = boundary + len(separator)
                    break
        piece = cleaned[start:end].strip()
        if piece and (not chunks or piece != chunks[-1]):
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class KnowledgeIngestion:
    """Cleans, chunks, embeds and stores documents. This does not change model weights."""

    def __init__(self, config: AppConfig, store: KnowledgeStore, embeddings: EmbeddingProvider) -> None:
        self.config = config
        self.store = store
        self.embeddings = embeddings

    def _log_failure(self, action: str, title: str, source: str, message: str) -> None:
        try:
            self.store.log_ingestion(
                action=action, status="failed", source=source, title=title, chunks=0, message=message
            )
        except Exception:  # pragma: no cover - logging must not hide the real error
            log.exception("Could not write ingestion failure log")

    def ingest_document(self, document: LoadedDocument, *, action: str = "import") -> IngestResult:
        title = (document.title or "Untitled").strip()
        source = (document.source_name or "Unknown source").strip()
        try:
            cleaned = clean_text(document.text)
            if len(cleaned) < MIN_DOCUMENT_CHARS:
                raise IngestionError(
                    f"Document is too short after cleaning ({len(cleaned)} characters, minimum {MIN_DOCUMENT_CHARS})."
                )
            content_hash = _sha256(cleaned)
            existing = self.store.find_document_by_hash(content_hash)
            if existing:
                self.store.log_ingestion(
                    action=action,
                    status="duplicate",
                    source=source,
                    title=title,
                    doc_id=existing,
                    chunks=0,
                    message="Identical content is already in the knowledge database.",
                )
                return IngestResult("duplicate", title, existing, 0, "Identical content already stored.", source)
            chunks = chunk_text(cleaned, self.config.retrieval.chunk_size, self.config.retrieval.chunk_overlap)
            if not chunks:
                raise IngestionError("Document produced no chunks.")
            vectors = self.embeddings.embed_passages(chunks)
            if len(vectors) != len(chunks):
                raise IngestionError(f"Embedding count mismatch: {len(vectors)} vectors for {len(chunks)} chunks.")
            doc_id = _sha256(f"{content_hash}|{title}|{document.url}")[:24]
            record = DocumentRecord(
                doc_id=doc_id,
                title=title,
                source_name=source,
                url=document.url or "",
                license=(document.license or DEFAULT_LICENSE).strip(),
                category=(document.category or "General").strip(),
                language=(document.language or "en").strip(),
                publication_date=document.publication_date,
                import_date=datetime.now(UTC).isoformat(timespec="seconds"),
                content_hash=content_hash,
                char_count=len(cleaned),
                metadata=dict(document.metadata or {}),
            )
            self.store.add_document(record, chunks, vectors, embedding_model=self.embeddings.model_name)
            self.store.log_ingestion(
                action=action,
                status="success",
                source=source,
                title=title,
                doc_id=doc_id,
                chunks=len(chunks),
                message=f"Stored {len(chunks)} chunk(s).",
            )
            log.info("Ingested '%s' as %s (%d chunks)", title, doc_id, len(chunks))
            return IngestResult("ingested", title, doc_id, len(chunks), "Stored in knowledge database.", source)
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            log.warning("Ingestion failed for '%s': %s", title, message)
            self._log_failure(action, title, source, message)
            return IngestResult("failed", title, None, 0, message, source)

    def ingest_path(
        self,
        path: str | Path,
        *,
        source_name: str | None = None,
        license: str | None = None,
        category: str | None = None,
        language: str = "en",
        action: str = "import",
    ) -> IngestBatch:
        target = Path(path)
        defaults: dict[str, Any] = {"language": language}
        if source_name:
            defaults["source_name"] = source_name
        if license:
            defaults["license"] = license
        if category:
            defaults["category"] = category
        batch = IngestBatch()
        try:
            documents = load_path(target, defaults)
        except DocumentLoadError as exc:
            message = str(exc)
            self._log_failure(action, target.name or str(target), str(target), message)
            batch.results.append(
                IngestResult("failed", target.name or str(target), message=message, source=str(target))
            )
            return batch
        for document in documents:
            batch.results.append(self.ingest_document(document, action=action))
        return batch

    def ingest_url(
        self,
        url: str,
        *,
        source_name: str | None = None,
        license: str | None = None,
        category: str | None = None,
        language: str = "en",
        action: str = "import",
    ) -> IngestResult:
        if not self.config.internet.enabled:
            return IngestResult(
                "failed",
                url,
                message="Internet access is disabled. Set internet.enabled: true in config/config.yaml or HELIOS_INTERNET_ENABLED=true.",
                source=url,
            )
        defaults: dict[str, Any] = {
            "source_name": source_name or "Web page",
            "license": license or "Unknown - verify redistribution rights before publishing",
            "category": category or "Web",
            "language": language,
        }
        try:
            document = fetch_url_document(
                url,
                timeout_seconds=self.config.internet.request_timeout_seconds,
                user_agent=self.config.internet.user_agent,
                defaults=defaults,
            )
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            self._log_failure(action, url, url, message)
            return IngestResult("failed", url, message=message, source=url)
        return self.ingest_document(document, action=action)
