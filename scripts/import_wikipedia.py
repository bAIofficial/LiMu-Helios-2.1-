"""Import English Wikipedia XML dumps into the local knowledge database.

Supports plain .xml and compressed .xml.bz2 dumps from
https://dumps.wikimedia.org/enwiki/. Only main-namespace articles are imported.
The text is converted from wikitext with a conservative cleaner; complex
templates and tables are removed. Imported text is CC BY-SA 4.0 with article
URLs and revision dates preserved.

Usage:
    python scripts/import_wikipedia.py --dump D:/dumps/enwiki-latest-pages-articles.xml.bz2 --limit 500
"""

from __future__ import annotations

import argparse
import bz2
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.configuration import ConfigError, load_config  # noqa: E402
from core.logging import get_logger, setup_logging  # noqa: E402
from knowledge.document_loader import LoadedDocument  # noqa: E402
from knowledge.embeddings import FastEmbedEmbeddings  # noqa: E402
from knowledge.ingestion import KnowledgeIngestion, clean_text  # noqa: E402
from knowledge.vector_store import KnowledgeStore  # noqa: E402

log = get_logger("import_wikipedia")

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_REF_RE = re.compile(r"<ref\b[^>]*/>|<ref\b[^>]*>.*?</ref>", re.S | re.I)
_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}", re.S)
_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
_MEDIA_LINK_RE = re.compile(r"\[\[\s*(?:File|Image|Category|Media)\s*:[^\]]*\]\]", re.I)
_WIKI_LINK_RE = re.compile(r"\[\[\s*(?:[^|\]]*\|)?([^\]]+)\]\]")
_EXTERNAL_LINK_LABEL_RE = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
_EXTERNAL_LINK_RE = re.compile(r"\[https?://\S+\]")
_HEADING_RE = re.compile(r"^\s*=+\s*(.*?)\s*=+\s*$", re.M)
_TAG_RE = re.compile(r"<[^>]+>")
_MAGIC_RE = re.compile(r"__[A-Z]+__")


class DumpError(RuntimeError):
    """Raised when a Wikipedia dump cannot be read."""


def wikitext_to_text(raw: str) -> str:
    """Conservative wikitext-to-plain-text conversion for editable articles."""
    text = _COMMENT_RE.sub("", raw)
    text = _REF_RE.sub("", text)
    for _ in range(10):
        new_text = _TEMPLATE_RE.sub("", text)
        if new_text == text:
            break
        text = new_text
    text = _TABLE_RE.sub("", text)
    text = _MEDIA_LINK_RE.sub("", text)
    text = _WIKI_LINK_RE.sub(r"\1", text)
    text = _EXTERNAL_LINK_LABEL_RE.sub(r"\1", text)
    text = _EXTERNAL_LINK_RE.sub("", text)
    text = _HEADING_RE.sub(r"\1", text)
    text = text.replace("'''", "").replace("''", "")
    text = _TAG_RE.sub("", text)
    text = _MAGIC_RE.sub("", text)
    return clean_text(text)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _direct(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if _local(child.tag) == name:
            return child
    return None


def _child_text(element: ET.Element, name: str) -> str:
    child = _direct(element, name)
    return "".join(child.itertext()).strip() if child is not None else ""


def parse_page(element: ET.Element) -> dict[str, Any]:
    title = _child_text(element, "title")
    namespace = _child_text(element, "ns")
    page_id = ""
    for child in element:
        if _local(child.tag) == "id":
            page_id = "".join(child.itertext()).strip()
            break
    redirect = _direct(element, "redirect") is not None
    revision = _direct(element, "revision")
    timestamp = ""
    raw_text = ""
    if revision is not None:
        timestamp = _child_text(revision, "timestamp")
        text_element = _direct(revision, "text")
        if text_element is None:
            for descendant in revision.iter():
                if _local(descendant.tag) == "text":
                    text_element = descendant
                    break
        if text_element is not None:
            raw_text = "".join(text_element.itertext())
    return {
        "title": title,
        "namespace": namespace,
        "page_id": page_id,
        "redirect": redirect,
        "timestamp": timestamp,
        "text": raw_text,
    }


def _open_dump(path: Path) -> Any:
    if path.suffix.lower() == ".bz2":
        return bz2.open(path, "rb")
    return path.open("rb")


def iter_pages(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with _open_dump(path) as handle:
            for _, element in ET.iterparse(handle, events=("end",)):
                if _local(element.tag) != "page":
                    continue
                yield parse_page(element)
                element.clear()
    except (OSError, ET.ParseError, EOFError) as exc:
        raise DumpError(f"Cannot read Wikipedia dump {path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import main-namespace articles from a Wikipedia XML dump.")
    parser.add_argument("--dump", required=True, help="Path to pages-articles.xml or pages-articles.xml.bz2")
    parser.add_argument("--limit", type=int, default=100, help="Maximum articles to store (default 100)")
    parser.add_argument("--min-chars", type=int, default=200, help="Skip articles shorter than this after cleaning")
    parser.add_argument("--source-name", default="English Wikipedia dump")
    parser.add_argument("--category", default="Wikipedia")
    parser.add_argument("--language", default="en")
    parser.add_argument("--include-redirects", action="store_true")
    args = parser.parse_args(argv)
    if args.limit < 1:
        print("Error: --limit must be at least 1.", file=sys.stderr)
        return 1
    dump_path = Path(args.dump).expanduser()
    if not dump_path.is_file():
        print(f"Error: dump file not found: {dump_path}", file=sys.stderr)
        return 1

    try:
        config = load_config()
        config.ensure_directories()
        setup_logging(config.logging.file, config.logging.level)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    store = KnowledgeStore(config.knowledge_db)
    embeddings = FastEmbedEmbeddings(
        config.embedding.model,
        config.embedding.cache_dir,
        batch_size=config.embedding.batch_size,
        dimension=config.embedding.dimension,
    )
    ingestion = KnowledgeIngestion(config, store, embeddings)
    processed = 0
    stored = 0
    duplicates = 0
    failed = 0
    skipped = 0
    first_errors: list[str] = []
    try:
        print(f"Reading {dump_path.name} ... (embedding model loads on first stored article)", flush=True)
        for page in iter_pages(dump_path):
            if page["namespace"] != "0" or not page["title"]:
                continue
            if page["redirect"] and not args.include_redirects:
                skipped += 1
                continue
            raw_text = page["text"]
            if raw_text.lower().lstrip().startswith("#redirect"):
                skipped += 1
                continue
            processed += 1
            text = wikitext_to_text(raw_text)
            if len(text) < args.min_chars:
                skipped += 1
            else:
                publication_date = page["timestamp"] or None
                document = LoadedDocument(
                    title=page["title"],
                    text=text,
                    source_name=args.source_name,
                    url=f"https://en.wikipedia.org/?curid={page['page_id']}" if page["page_id"] else "",
                    license="CC BY-SA 4.0",
                    category=args.category,
                    language=args.language,
                    publication_date=publication_date,
                    metadata={
                        "page_id": page["page_id"],
                        "revision_timestamp": page["timestamp"],
                        "provider": "Wikipedia XML dump",
                        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                        "converted_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    },
                )
                result = ingestion.ingest_document(document, action="wikipedia")
                if result.status == "ingested":
                    stored += 1
                elif result.status == "duplicate":
                    duplicates += 1
                else:
                    failed += 1
                    if len(first_errors) < 10:
                        first_errors.append(f"{page['title']}: {result.message}")
            if processed % 20 == 0:
                print(
                    f"  processed={processed} stored={stored} duplicates={duplicates} skipped={skipped} failed={failed}",
                    flush=True,
                )
            if stored + duplicates >= args.limit:
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Already stored articles remain in the database.")
    except DumpError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if stored == 0:
            store.close()
            return 1
    finally:
        store.close()

    print("")
    print(
        f"Wikipedia import summary: processed={processed}, stored={stored}, duplicates={duplicates}, skipped={skipped}, failed={failed}"
    )
    print("License: CC BY-SA 4.0. Keep attribution when sharing imported text.")
    for error in first_errors:
        print(f"  failed: {error}", file=sys.stderr)
    return 0 if stored > 0 or (failed == 0 and processed > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
