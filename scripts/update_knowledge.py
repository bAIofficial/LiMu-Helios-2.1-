"""Fetch recent knowledge from configured online sources (manual or scheduled).

Run manually:
    python scripts/update_knowledge.py
    python scripts/update_knowledge.py --source arxiv_ai --limit 2

For scheduled updates, call this script from Windows Task Scheduler or cron.
Internet access must be enabled in config/config.yaml (internet.enabled: true).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.configuration import ConfigError, load_config  # noqa: E402
from core.logging import setup_logging  # noqa: E402
from knowledge.embeddings import FastEmbedEmbeddings  # noqa: E402
from knowledge.ingestion import KnowledgeIngestion  # noqa: E402
from knowledge.recent import KnowledgeUpdater, UpdateError  # noqa: E402
from knowledge.source_manager import SourceError, SourceManager  # noqa: E402
from knowledge.vector_store import KnowledgeStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch recent items from permitted online sources into local knowledge."
    )
    parser.add_argument("--source", default=None, help="Update source id (default: all enabled sources)")
    parser.add_argument("--limit", type=int, default=None, help="Maximum items for this run (bounded by config)")
    parser.add_argument("--list", action="store_true", help="List configured update sources and exit")
    args = parser.parse_args(argv)
    try:
        config = load_config()
        config.ensure_directories()
        setup_logging(config.logging.file, config.logging.level)
        sources = SourceManager(config.datasets_dir / "sources.json")
    except (ConfigError, SourceError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.list:
        for source in sources.update_sources():
            print(f"{source.id}: {source.name} | {source.type} | license: {source.license}")
        return 0
    if not config.internet.enabled:
        print(
            "Internet access is disabled. Set internet.enabled: true in config/config.yaml or "
            "HELIOS_INTERNET_ENABLED=true before running an update.",
            file=sys.stderr,
        )
        return 2

    store = KnowledgeStore(config.knowledge_db)
    embeddings = FastEmbedEmbeddings(
        config.embedding.model,
        config.embedding.cache_dir,
        batch_size=config.embedding.batch_size,
        dimension=config.embedding.dimension,
    )
    ingestion = KnowledgeIngestion(config, store, embeddings)
    updater = KnowledgeUpdater(config, ingestion, store, sources)
    exit_code = 0
    try:
        results = updater.update(args.source, limit=args.limit)
        for result in results:
            print(
                f"[{result.source_id}] {result.status}: fetched={result.fetched} added={result.ingested} "
                f"duplicates={result.duplicates} failed={result.failed}. {result.message}"
            )
            for item in result.items:
                print(f"  - {item.get('status')}: {item.get('title')}")
            if result.status == "failed":
                exit_code = 1
    except (UpdateError, SourceError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        exit_code = 1
    except KeyboardInterrupt:
        print("\nUpdate interrupted. Stored items remain in the knowledge database.", file=sys.stderr)
        exit_code = 130
    finally:
        store.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
