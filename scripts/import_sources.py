"""Import local presets, files, folders or permitted URLs into Helios knowledge.

Usage:
    python scripts/import_sources.py --list
    python scripts/import_sources.py --source-id helios_seed
    python scripts/import_sources.py --path datasets/seed --license CC0-1.0 --source-name "My notes"
    python scripts/import_sources.py --url https://example.org/article --license "CC BY 4.0"

URLs require internet.enabled: true in config/config.yaml (or HELIOS_INTERNET_ENABLED=true).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.configuration import ConfigError, load_config  # noqa: E402
from knowledge.embeddings import FastEmbedEmbeddings  # noqa: E402
from knowledge.ingestion import IngestBatch, IngestResult, KnowledgeIngestion  # noqa: E402
from knowledge.source_manager import SourceError, SourceManager  # noqa: E402
from knowledge.vector_store import KnowledgeStore  # noqa: E402


def _print_result(result: IngestResult) -> None:
    if result.status == "ingested":
        print(f"  [ingested] {result.title} -> {result.doc_id} ({result.chunks} chunk(s))")
    elif result.status == "duplicate":
        print(f"  [duplicate] {result.title} -> {result.doc_id}")
    else:
        print(f"  [failed] {result.title}: {result.message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import documents into the Helios knowledge database.")
    parser.add_argument("--list", action="store_true", help="List configured local and update sources")
    parser.add_argument("--source-id", default=None, help="Local preset id from datasets/sources.json, or 'all'")
    parser.add_argument("--path", default=None, help="File or directory to import")
    parser.add_argument("--url", default=None, help="Public URL to import (requires internet enabled)")
    parser.add_argument("--license", default=None, help="License label to store with imported documents")
    parser.add_argument("--source-name", default=None, help="Source name to store with imported documents")
    parser.add_argument("--category", default=None, help="Category label")
    parser.add_argument("--language", default="en")
    args = parser.parse_args(argv)

    try:
        config = load_config()
        config.ensure_directories()
        sources = SourceManager(config.datasets_dir / "sources.json")
    except (ConfigError, SourceError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.list or not any([args.source_id, args.path, args.url]):
        print("Local source presets (python scripts/import_sources.py --source-id <id>):")
        for source in sources.local_sources():
            print(f"  {source.id:<18} {source.path}  | license: {source.license} | category: {source.category}")
            if source.description:
                print(f"      {source.description}")
        print("")
        print("Online update sources (/knowledge update [id]):")
        for source in sources.update_sources():
            print(f"  {source.id:<18} {source.type}: {source.url}")
            print(f"      license: {source.license}; category: {source.category}")
        print("")
        print("Always verify the license and terms of a source before importing or redistributing it.")
        return 0

    store = KnowledgeStore(config.knowledge_db)
    embeddings = FastEmbedEmbeddings(
        config.embedding.model,
        config.embedding.cache_dir,
        batch_size=config.embedding.batch_size,
        dimension=config.embedding.dimension,
    )
    ingestion = KnowledgeIngestion(config, store, embeddings)
    all_results: list[IngestResult] = []
    try:
        if args.source_id:
            selected = (
                sources.local_sources() if args.source_id == "all" else [sources.get_local_source(args.source_id)]
            )
            for source in selected:
                base = config.root.resolve()
                path = (base / source.path).resolve()
                if base not in path.parents and path != base:
                    print(f"Error: preset path escapes the project: {source.path}", file=sys.stderr)
                    continue
                print(f"Importing local preset '{source.id}' from {path} ...")
                batch: IngestBatch = ingestion.ingest_path(
                    path,
                    source_name=args.source_name or source.name,
                    license=args.license or source.license,
                    category=args.category or source.category,
                    language=args.language,
                )
                all_results.extend(batch.results)
                for result in batch.results:
                    _print_result(result)
        if args.path:
            path = Path(args.path).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            print(f"Importing path {path} ...")
            batch = ingestion.ingest_path(
                path,
                source_name=args.source_name,
                license=args.license,
                category=args.category,
                language=args.language,
            )
            all_results.extend(batch.results)
            for result in batch.results:
                _print_result(result)
        if args.url:
            print(f"Importing URL {args.url} ...")
            result = ingestion.ingest_url(
                args.url,
                source_name=args.source_name,
                license=args.license,
                category=args.category,
                language=args.language,
            )
            all_results.append(result)
            _print_result(result)
    except SourceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        store.close()
        return 1
    finally:
        store.close()

    ingested = sum(1 for result in all_results if result.status == "ingested")
    duplicates = sum(1 for result in all_results if result.status == "duplicate")
    failed = sum(1 for result in all_results if result.status == "failed")
    print(f"Summary: {ingested} imported, {duplicates} duplicate(s), {failed} failed.")
    if args.path or args.url or args.source_id:
        if not args.license and args.source_id != "helios_seed":
            print(
                "Note: documents imported without a license label are stored as 'Unknown - verify redistribution rights'."
            )
    return 0 if failed == 0 and (ingested + duplicates) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
