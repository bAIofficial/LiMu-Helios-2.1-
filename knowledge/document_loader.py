"""Document loading, URL safety checks and text extraction."""

from __future__ import annotations

import ipaddress
import json
import socket
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_URL_BYTES = 8 * 1024 * 1024
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".html", ".htm", ".json", ".jsonl", ".pdf"}
DEFAULT_LICENSE = "Unknown - verify redistribution rights before publishing"


class DocumentLoadError(RuntimeError):
    """Raised when a document cannot be loaded safely."""


@dataclass
class LoadedDocument:
    title: str
    text: str
    source_name: str = "Local file"
    url: str = ""
    license: str = DEFAULT_LICENSE
    category: str = "General"
    language: str = "en"
    publication_date: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


_SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "canvas", "nav", "footer"}
_BLOCK_TAGS = {
    "article",
    "section",
    "div",
    "p",
    "br",
    "li",
    "ul",
    "ol",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "tr",
    "table",
    "blockquote",
    "pre",
    "hr",
    "header",
    "main",
}


class _HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS and self._skip_depth == 0:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS and self._skip_depth == 0:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str | None]:
    """Return readable text and the HTML title (if present)."""
    parser = _HtmlTextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:  # HTMLParser is lenient; keep a clear error path
        raise DocumentLoadError(f"Cannot parse HTML: {exc}") from exc
    title = " ".join("".join(parser.title_parts).split()) or None
    return "".join(parser.parts), title


def _decode_bytes(raw: bytes, path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError(f"{path.name} is not valid UTF-8 text. Convert it to UTF-8 before import.")


def _validate_optional_url(url: str) -> str:
    url = url.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DocumentLoadError(f"Invalid document URL (only http/https are allowed): {url}")
    if parsed.username or parsed.password:
        raise DocumentLoadError("Document URLs must not contain embedded credentials.")
    return url


def _string(value: Any, fallback: str) -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _doc_from_record(record: dict[str, Any], defaults: dict[str, Any], source_label: str) -> LoadedDocument:
    text = record.get("text", record.get("content", record.get("body")))
    if not isinstance(text, str) or not text.strip():
        raise DocumentLoadError(f"{source_label}: record has no non-empty 'text' or 'content' field.")
    reserved = {
        "title",
        "text",
        "content",
        "body",
        "source_name",
        "url",
        "license",
        "category",
        "language",
        "publication_date",
        "metadata",
    }
    extra = {key: value for key, value in record.items() if key not in reserved}
    metadata = dict(defaults.get("metadata") or {})
    metadata.update(extra)
    return LoadedDocument(
        title=_string(record.get("title"), _string(defaults.get("title"), source_label)),
        text=text,
        source_name=_string(record.get("source_name"), _string(defaults.get("source_name"), "Local file")),
        url=_validate_optional_url(_string(record.get("url"), _string(defaults.get("url"), ""))),
        license=_string(record.get("license"), _string(defaults.get("license"), DEFAULT_LICENSE)),
        category=_string(record.get("category"), _string(defaults.get("category"), "General")),
        language=_string(record.get("language"), _string(defaults.get("language"), "en")),
        publication_date=(
            str(record["publication_date"])
            if record.get("publication_date") is not None
            else defaults.get("publication_date")
        ),
        metadata=metadata,
    )


def _load_json(path: Path, raw_text: str, defaults: dict[str, Any]) -> list[LoadedDocument]:
    if path.suffix.lower() == ".jsonl":
        records: list[Any] = []
        for number, line in enumerate(raw_text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DocumentLoadError(f"{path.name}: invalid JSON on line {number}: {exc}") from exc
    else:
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise DocumentLoadError(f"{path.name}: invalid JSON: {exc}") from exc
        if isinstance(payload, dict) and isinstance(payload.get("documents"), list):
            records = payload["documents"]
        elif isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = [payload]
        else:
            raise DocumentLoadError(f"{path.name}: JSON must be an object, a list of objects, or a 'documents' list.")
    documents: list[LoadedDocument] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise DocumentLoadError(f"{path.name}: record {index} is not a JSON object.")
        documents.append(_doc_from_record(record, defaults, f"{path.name} record {index}"))
    if not documents:
        raise DocumentLoadError(f"{path.name}: no document records found.")
    return documents


def load_file(path: Path, defaults: dict[str, Any] | None = None) -> list[LoadedDocument]:
    """Load one supported file into one or more documents."""
    file_path = Path(path)
    defaults = dict(defaults or {})
    if not file_path.is_file():
        raise DocumentLoadError(f"File not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        raise DocumentLoadError(
            f"Unsupported file type '{suffix or '(none)'}' for {file_path.name}. "
            f"Supported: {', '.join(sorted(TEXT_SUFFIXES))}."
        )
    if file_path.stat().st_size > MAX_FILE_BYTES:
        raise DocumentLoadError(f"{file_path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    base_defaults = dict(defaults)
    source_name_default = _string(base_defaults.get("source_name"), file_path.parent.name or "Local file")
    base_defaults.setdefault("source_name", source_name_default)

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - dependency is in requirements
            raise DocumentLoadError("PDF import needs pypdf. Install requirements.txt.") from exc
        try:
            reader = PdfReader(str(file_path))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            raise DocumentLoadError(f"Cannot extract text from {file_path.name}: {exc}") from exc
        if not text.strip():
            raise DocumentLoadError(f"{file_path.name}: no extractable text (scanned PDFs need OCR).")
        base_defaults.setdefault("title", file_path.stem.replace("_", " ").replace("-", " "))
        return [_doc_from_record({"text": text}, base_defaults, file_path.name)]

    raw_text = _decode_bytes(file_path.read_bytes(), file_path)
    if suffix in {".json", ".jsonl"}:
        return _load_json(file_path, raw_text, base_defaults)

    title = _string(base_defaults.get("title"), "")
    if suffix in {".html", ".htm"}:
        text, html_title = html_to_text(raw_text)
        title = title or html_title or file_path.stem.replace("_", " ").replace("-", " ")
    else:
        text = raw_text
        if not title:
            for line in raw_text.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    title = stripped[2:].strip()
                    break
        title = title or file_path.stem.replace("_", " ").replace("-", " ")
    if not text.strip():
        raise DocumentLoadError(f"{file_path.name}: document is empty.")
    return [_doc_from_record({"title": title, "text": text}, base_defaults, file_path.name)]


def load_path(path: str | Path, defaults: dict[str, Any] | None = None) -> list[LoadedDocument]:
    """Load a file or every supported file in a directory (recursively)."""
    target = Path(path)
    if not target.exists():
        raise DocumentLoadError(f"Path not found: {target}")
    if target.is_file():
        return load_file(target, defaults)
    if not target.is_dir():
        raise DocumentLoadError(f"Unsupported path: {target}")
    defaults = dict(defaults or {})
    defaults.pop("title", None)
    defaults.setdefault("source_name", target.name or "Local directory")
    documents: list[LoadedDocument] = []
    files = sorted(
        item
        for item in target.rglob("*")
        if item.is_file()
        and item.suffix.lower() in TEXT_SUFFIXES
        and not any(part.startswith(".") for part in item.relative_to(target).parts)
    )
    if not files:
        raise DocumentLoadError(f"No supported documents found in {target}.")
    for file_path in files:
        documents.extend(load_file(file_path, defaults))
    return documents


def validate_public_url(url: str) -> str:
    """Allow only http/https URLs that resolve to public IP addresses."""
    url = url.strip()
    if any(character in url for character in ("\r", "\n", "\x00")):
        raise DocumentLoadError("URL contains control characters.")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise DocumentLoadError("Only http/https URLs with a host name are allowed.")
    if parsed.username or parsed.password:
        raise DocumentLoadError("URLs must not contain embedded credentials.")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise DocumentLoadError(f"Cannot resolve host '{parsed.hostname}': {exc}") from exc
    for info in addresses:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise DocumentLoadError(
                f"Refusing to fetch '{parsed.hostname}': it resolves to a non-public address ({ip})."
            )
    return parsed.geturl()


def fetch_url_document(
    url: str,
    *,
    timeout_seconds: float = 30.0,
    user_agent: str = "LiMu-Helios/2.1",
    defaults: dict[str, Any] | None = None,
) -> LoadedDocument:
    """Fetch a public HTML/plain-text/JSON URL as one document."""
    safe_url = validate_public_url(url)
    defaults = dict(defaults or {})
    headers = {"User-Agent": user_agent, "Accept": "text/html, text/plain, application/json;q=0.9, */*;q=0.1"}
    try:
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout_seconds, connect=10.0)) as client:
            with client.stream("GET", safe_url, headers=headers) as response:
                if response.status_code >= 400:
                    raise DocumentLoadError(f"HTTP {response.status_code} while fetching {safe_url}")
                safe_url = validate_public_url(str(response.url))
                content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                allowed_types = {
                    "text/html",
                    "application/xhtml+xml",
                    "text/plain",
                    "text/markdown",
                    "application/json",
                    "text/xml",
                    "application/xml",
                }
                if content_type and content_type not in allowed_types:
                    raise DocumentLoadError(
                        f"Unsupported content type '{content_type}' at {safe_url}. Only text, HTML, JSON and XML pages are supported."
                    )
                raw = bytearray()
                for chunk in response.iter_bytes(64 * 1024):
                    raw.extend(chunk)
                    if len(raw) > MAX_URL_BYTES:
                        raise DocumentLoadError(f"Page is larger than {MAX_URL_BYTES // (1024 * 1024)} MB: {safe_url}")
                encoding = response.encoding or "utf-8"
                try:
                    text = bytes(raw).decode(encoding, errors="replace")
                except LookupError:
                    text = bytes(raw).decode("utf-8", errors="replace")
    except httpx.HTTPError as exc:
        raise DocumentLoadError(f"Cannot fetch {safe_url}: {exc}") from exc

    title = _string(defaults.get("title"), "")
    if content_type in {"text/html", "application/xhtml+xml"} or "<html" in text[:500].lower():
        body, html_title = html_to_text(text)
        title = title or html_title or urlparse(safe_url).netloc
    elif content_type == "application/json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DocumentLoadError(f"Invalid JSON at {safe_url}: {exc}") from exc
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        title = title or urlparse(safe_url).netloc
    else:
        body = text
        title = title or urlparse(safe_url).netloc
    if not body.strip():
        raise DocumentLoadError(f"No text found at {safe_url}. The page may need JavaScript.")
    defaults["title"] = title
    defaults["url"] = safe_url
    return _doc_from_record({"text": body}, defaults, safe_url)
