"""Optional recent-information updates from permitted public sources."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from core.configuration import AppConfig
from core.logging import get_logger
from knowledge.document_loader import LoadedDocument, html_to_text, validate_public_url
from knowledge.ingestion import IngestResult, KnowledgeIngestion
from knowledge.source_manager import SourceDefinition, SourceManager
from knowledge.vector_store import KnowledgeStore

log = get_logger("knowledge.recent")
MAX_FEED_BYTES = 4 * 1024 * 1024


class UpdateError(RuntimeError):
    """Raised when online updates cannot start."""


@dataclass
class UpdateResult:
    source_id: str
    source_name: str
    status: str
    fetched: int = 0
    ingested: int = 0
    duplicates: int = 0
    failed: int = 0
    message: str = ""
    items: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _FeedItem:
    title: str
    link: str
    summary: str
    published: datetime | None
    identifier: str


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _first_child(element: ET.Element, names: set[str]) -> ET.Element | None:
    for child in element:
        if _local_name(child.tag) in names:
            return child
    return None


def _child_text(element: ET.Element, names: set[str]) -> str:
    child = _first_child(element, names)
    if child is None:
        return ""
    return "".join(child.itertext()).strip()


def parse_feed_datetime(value: str) -> datetime | None:
    text = value.strip()
    if not text:
        return None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        parsed = None
    if parsed is None:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def parse_feed(xml_bytes: bytes) -> list[_FeedItem]:
    """Parse RSS 2.0 or Atom feed items with ElementTree."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise UpdateError(f"Invalid RSS/Atom XML: {exc}") from exc
    items: list[_FeedItem] = []
    for element in root.iter():
        local = _local_name(element.tag)
        if local == "item":
            title = _child_text(element, {"title"})
            link = _child_text(element, {"link"})
            raw_summary = _child_text(element, {"description", "summary", "encoded", "content"})
            published = parse_feed_datetime(_child_text(element, {"pubdate", "published", "updated", "date"}))
            identifier = _child_text(element, {"guid", "id"}) or link or title
        elif local == "entry":
            title = _child_text(element, {"title"})
            link = ""
            for child in element:
                if _local_name(child.tag) == "link":
                    href = child.attrib.get("href", "").strip()
                    rel = child.attrib.get("rel", "alternate").lower()
                    if href and rel in {"alternate", ""}:
                        link = href
                        break
                    if href and not link:
                        link = href
            raw_summary = _child_text(element, {"summary", "content"})
            published = parse_feed_datetime(_child_text(element, {"published", "updated"}))
            identifier = _child_text(element, {"id"}) or link or title
        else:
            continue
        if not title:
            continue
        summary, _ = html_to_text(raw_summary)
        items.append(
            _FeedItem(
                title=title, link=link.strip(), summary=summary.strip(), published=published, identifier=identifier
            )
        )
    return items


def _safe_link(url: str) -> str:
    url = url.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and parsed.netloc and not parsed.username and not parsed.password:
        return url
    return ""


class KnowledgeUpdater:
    """Fetches new items from configured sources and ingests them locally.

    Each item is ingested in its own transaction. A failed item is logged and
    does not stop the rest of the update. Running the update again retries
    failed items and skips content that is already stored.
    """

    def __init__(
        self,
        config: AppConfig,
        ingestion: KnowledgeIngestion,
        store: KnowledgeStore,
        sources: SourceManager,
    ) -> None:
        self.config = config
        self.ingestion = ingestion
        self.store = store
        self.sources = sources

    def update(self, source_id: str | None = None, *, limit: int | None = None) -> list[UpdateResult]:
        if not self.config.internet.enabled:
            raise UpdateError(
                "Internet access is disabled. Enable internet.enabled in config/config.yaml "
                "(or set HELIOS_INTERNET_ENABLED=true) before running a knowledge update."
            )
        if source_id:
            selected = [self.sources.get_update_source(source_id)]
        else:
            selected = [source for source in self.sources.update_sources() if source.enabled_default]
        return [self._update_source(source, limit=limit) for source in selected]

    def _update_source(self, source: SourceDefinition, *, limit: int | None = None) -> UpdateResult:
        max_items = limit or source.max_items or self.config.internet.max_items_per_source
        max_items = max(1, min(int(max_items), self.config.internet.max_items_per_source))
        try:
            validate_public_url(source.url)
            if source.type == "wikipedia":
                items = self._fetch_wikipedia(source, max_items)
                documents, item_failures = self._wikipedia_documents(source, items)
            elif source.type == "feed":
                documents, item_failures = self._feed_documents(source, max_items)
            else:  # pragma: no cover - SourceManager rejects other types
                raise UpdateError(f"Unsupported update source type: {source.type}")
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            log.warning("Update source '%s' failed: %s", source.id, message)
            self.store.log_ingestion(
                action="update", status="failed", source=source.name, title=source.id, chunks=0, message=message
            )
            return UpdateResult(source.id, source.name, "failed", message=message)

        result = UpdateResult(
            source.id, source.name, "unchanged", fetched=len(documents) + item_failures, failed=item_failures
        )
        for document in documents:
            ingest: IngestResult = self.ingestion.ingest_document(document, action="update")
            result.items.append(
                {"title": ingest.title, "status": ingest.status, "doc_id": ingest.doc_id, "message": ingest.message}
            )
            if ingest.status == "ingested":
                result.ingested += 1
            elif ingest.status == "duplicate":
                result.duplicates += 1
            else:
                result.failed += 1
        if result.ingested > 0:
            result.status = "updated"
            result.message = f"Added {result.ingested} new document(s)."
        elif result.failed > 0 and result.fetched > 0 and result.ingested == 0:
            result.status = "failed" if result.failed == result.fetched else "partial"
            result.message = "No new documents were added; some items failed."
        elif result.fetched == 0:
            result.status = "unchanged"
            result.message = "No new items passed the date filter."
        else:
            result.message = "All fetched items were already stored."
        self.store.log_ingestion(
            action="update",
            status="success" if result.ingested else ("failed" if result.status == "failed" else "duplicate"),
            source=source.name,
            title=source.id,
            chunks=result.ingested,
            message=f"fetched={result.fetched} ingested={result.ingested} duplicates={result.duplicates} failed={result.failed}",
        )
        return result

    def _client(self) -> httpx.Client:
        timeout = httpx.Timeout(self.config.internet.request_timeout_seconds, connect=10.0)
        return httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers={
                "User-Agent": self.config.internet.user_agent,
                "Accept": "application/json, application/atom+xml, application/rss+xml, application/xml, text/xml, */*;q=0.1",
            },
        )

    def _fetch_wikipedia(self, source: SourceDefinition, max_items: int) -> list[dict[str, Any]]:
        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": source.query or "Category:Featured_articles",
            "gcmtype": "page",
            "gcmlimit": str(max_items),
            "gcmsort": "timestamp",
            "gcmdir": "desc",
            "prop": "info|revisions",
            "rvprop": "timestamp",
            "inprop": "url",
            "format": "json",
            "formatversion": "2",
        }
        with self._client() as client:
            response = client.get(source.url, params=params)
            response.raise_for_status()
            if len(response.content) > MAX_FEED_BYTES:
                raise UpdateError("Wikipedia API response is too large.")
            try:
                payload = response.json()
            except ValueError as exc:
                raise UpdateError(f"Wikipedia API returned invalid JSON: {exc}") from exc
            if "error" in payload:
                raise UpdateError(f"Wikipedia API error: {payload['error']}")
            pages = payload.get("query", {}).get("pages", [])
            if not isinstance(pages, list):
                return []
            selected = sorted([page for page in pages if isinstance(page, dict)], key=lambda page: page.get("index", 0))
            results: list[dict[str, Any]] = []
            for page in selected[:max_items]:
                title = str(page.get("title", "")).strip()
                if not title:
                    continue
                revisions = page.get("revisions") or []
                revision_date = None
                if revisions and isinstance(revisions[0], dict):
                    revision_date = revisions[0].get("timestamp")
                extract_params = {
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": "1",
                    "exsectionformat": "plain",
                    "titles": title,
                    "redirects": "1",
                    "format": "json",
                    "formatversion": "2",
                }
                extract_response = client.get(source.url, params=extract_params)
                extract_response.raise_for_status()
                try:
                    extract_payload = extract_response.json()
                except ValueError:
                    extract_payload = {}
                extract_pages = extract_payload.get("query", {}).get("pages", [])
                extract = ""
                if extract_pages and isinstance(extract_pages[0], dict):
                    extract = str(extract_pages[0].get("extract", "") or "")
                results.append(
                    {
                        "title": title,
                        "url": str(page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
                        "publication_date": str(revision_date) if revision_date else None,
                        "extract": extract,
                        "pageid": page.get("pageid"),
                    }
                )
            return results

    def _wikipedia_documents(
        self, source: SourceDefinition, items: list[dict[str, Any]]
    ) -> tuple[list[LoadedDocument], int]:
        documents: list[LoadedDocument] = []
        failures = 0
        for item in items:
            extract = str(item.get("extract") or "").strip()
            if len(extract) < 50:
                failures += 1
                self.store.log_ingestion(
                    action="update",
                    status="failed",
                    source=source.name,
                    title=str(item.get("title", "")),
                    message="Wikipedia page had no usable extract.",
                    chunks=0,
                )
                continue
            documents.append(
                LoadedDocument(
                    title=str(item["title"]),
                    text=extract,
                    source_name=source.name,
                    url=_safe_link(str(item.get("url", ""))),
                    license=source.license,
                    category=source.category,
                    language="en",
                    publication_date=item.get("publication_date"),
                    metadata={
                        "pageid": item.get("pageid"),
                        "provider": "Wikipedia API",
                        "license_url": source.license_url,
                    },
                )
            )
        return documents, failures

    def _feed_documents(self, source: SourceDefinition, max_items: int) -> tuple[list[LoadedDocument], int]:
        with self._client() as client:
            with client.stream("GET", source.url) as response:
                response.raise_for_status()
                raw = bytearray()
                for chunk in response.iter_bytes(65536):
                    raw.extend(chunk)
                    if len(raw) > MAX_FEED_BYTES:
                        raise UpdateError(f"Feed is larger than {MAX_FEED_BYTES // (1024 * 1024)} MB.")
        feed_items = parse_feed(bytes(raw))
        cutoff = (
            datetime.now(UTC) - timedelta(days=self.config.internet.max_age_days)
            if self.config.internet.max_age_days > 0
            else None
        )
        selected: list[_FeedItem] = []
        for item in feed_items:
            if not item.title or len(item.summary) < 20:
                continue
            if cutoff is not None and item.published is not None and item.published < cutoff:
                continue
            selected.append(item)
            if len(selected) >= max_items:
                break
        documents: list[LoadedDocument] = []
        for item in selected:
            text = f"{item.title}\n\n{item.summary}\n\nSource: {source.name}\nLink: {_safe_link(item.link)}"
            documents.append(
                LoadedDocument(
                    title=item.title,
                    text=text,
                    source_name=source.name,
                    url=_safe_link(item.link),
                    license=source.license,
                    category=source.category,
                    language="en",
                    publication_date=item.published.isoformat() if item.published else None,
                    metadata={
                        "feed_id": item.identifier,
                        "provider": "RSS/Atom feed",
                        "license_url": source.license_url,
                        "feed_url": source.url,
                    },
                )
            )
        return documents, 0
