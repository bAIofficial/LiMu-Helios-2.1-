"""Unit tests for document processing, ingestion, retrieval and citations."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.configuration import PROJECT_ROOT
from core.engine import HeliosEngine
from knowledge.citations import citation_metrics, extract_citations, format_source_lines
from knowledge.document_loader import (
    DocumentLoadError,
    LoadedDocument,
    html_to_text,
    load_file,
    load_path,
    validate_public_url,
)
from knowledge.embeddings import EmbeddingError, FastEmbedEmbeddings
from knowledge.ingestion import IngestionError, KnowledgeIngestion, chunk_text, clean_text
from knowledge.ranking import hybrid_rank
from knowledge.retriever import Retriever
from knowledge.source_manager import SourceError, SourceManager
from knowledge.vector_store import KnowledgeStore
from tests.conftest import ToyEmbeddings, integration_enabled, make_test_config

DOCS = [
    LoadedDocument(
        title="Photosynthesis",
        text=(
            "Photosynthesis lets plants use light energy to turn carbon dioxide and water into sugars. "
            "Oxygen is released as a by-product. Chlorophyll in chloroplasts absorbs light."
        ),
        source_name="Test docs",
        url="local://photosynthesis",
        license="CC0-1.0",
        category="Science",
    ),
    LoadedDocument(
        title="Python language",
        text=(
            "Python is a programming language created by Guido van Rossum. It first appeared in 1991 "
            "and emphasizes readable code and indentation. CPython is the reference implementation."
        ),
        source_name="Test docs",
        url="local://python",
        license="CC0-1.0",
        category="Technology",
    ),
    LoadedDocument(
        title="Roman Republic",
        text=(
            "The Roman Republic began traditionally in 509 BCE. The Senate, consuls and popular assemblies "
            "shared political power. Octavian became Augustus in 27 BCE."
        ),
        source_name="Test docs",
        url="local://rome",
        license="CC0-1.0",
        category="History",
    ),
]


def attach_toy_knowledge(engine: HeliosEngine) -> ToyEmbeddings:
    toy = ToyEmbeddings()
    engine.retriever = Retriever(engine.knowledge_store, toy, engine.config.retrieval, engine.config.ui)
    engine.ingestion = KnowledgeIngestion(engine.config, engine.knowledge_store, toy)
    return toy


def test_clean_text_normalizes_whitespace_and_control_characters() -> None:
    raw = "  Hello\r\nworld\u00a0\x00test  \r\n\r\n\r\n\r\nSecond\t line \r\n"
    cleaned = clean_text(raw)
    assert cleaned == "Hello\nworld test\n\nSecond line"
    assert "\x00" not in cleaned
    assert "\r" not in cleaned


def test_chunk_text_respects_size_overlap_and_boundaries() -> None:
    text = " ".join(f"Sentence number {index} contains useful information." for index in range(60))
    chunks = chunk_text(text, chunk_size=300, overlap=40)
    assert len(chunks) > 2
    assert all(0 < len(chunk) <= 300 for chunk in chunks)
    assert chunks[0] != chunks[1]
    assert chunk_text("A short text.", 300, 40) == ["A short text."]
    with pytest.raises(IngestionError):
        chunk_text(text, 50, 10)
    with pytest.raises(IngestionError):
        chunk_text(text, 300, 300)


def test_load_html_and_json_documents(tmp_path: Path) -> None:
    html = tmp_path / "page.html"
    html.write_text(
        "<html><head><title>My Page</title><style>.x{}</style></head><body><h1>Heading</h1><p>Hello <b>world</b>.</p><script>alert(1)</script></body></html>",
        encoding="utf-8",
    )
    documents = load_file(html)
    assert documents[0].title == "My Page"
    assert "Hello world" in documents[0].text
    assert "alert" not in documents[0].text
    assert ".x{}" not in documents[0].text
    body, title = html_to_text("<p>One</p><p>Two</p>")
    assert "One" in body and "Two" in body and title is None

    jsonl = tmp_path / "docs.jsonl"
    jsonl.write_text(
        json.dumps({"title": "A", "content": "Alpha content with enough text.", "license": "CC0-1.0"})
        + "\n\n"
        + json.dumps({"title": "B", "text": "Beta content with enough text.", "category": "Tests"})
        + "\n",
        encoding="utf-8",
    )
    docs = load_file(jsonl)
    assert [doc.title for doc in docs] == ["A", "B"]
    assert docs[0].license == "CC0-1.0"
    assert docs[1].category == "Tests"
    bad = tmp_path / "bad.json"
    bad.write_text('{"no_text": true}', encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        load_file(bad)
    unsupported = tmp_path / "file.exe"
    unsupported.write_bytes(b"MZ")
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_file(unsupported)


def test_load_path_ignores_hidden_children_but_not_dot_dirs_above(tmp_path: Path) -> None:
    root = tmp_path / ".hidden-parent" / "docs"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Title A\n\nUseful content for ingestion.", encoding="utf-8")
    (root / "b.txt").write_text("Useful content in a text file.", encoding="utf-8")
    (root / ".secret").mkdir()
    (root / ".secret" / "hidden.txt").write_text("Hidden content", encoding="utf-8")
    docs = load_path(root)
    assert sorted(doc.title for doc in docs) == ["Title A", "b"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DocumentLoadError, match="No supported documents"):
        load_path(empty)


def test_url_safety_blocks_private_and_bad_schemes() -> None:
    with pytest.raises(DocumentLoadError):
        validate_public_url("file:///etc/passwd")
    with pytest.raises(DocumentLoadError):
        validate_public_url("http://127.0.0.1/admin")
    with pytest.raises(DocumentLoadError):
        validate_public_url("http://localhost:8000/")
    with pytest.raises(DocumentLoadError):
        validate_public_url("https://user:pass@example.org/")
    with pytest.raises(DocumentLoadError):
        validate_public_url("https://example.org/\nheader")


def test_hybrid_rank_combines_semantic_and_keyword_scores() -> None:
    def candidate(chunk_id: int, semantic: float | None = None, keyword: float | None = None):
        return SimpleNamespace(
            chunk_id=chunk_id,
            doc_id=f"d{chunk_id}",
            text=f"text {chunk_id}",
            title=f"Title {chunk_id}",
            source_name="tests",
            url="",
            license="CC0-1.0",
            category="Test",
            language="en",
            publication_date=None,
            import_date="2026-01-01T00:00:00+00:00",
            semantic_score=semantic,
            keyword_score=keyword,
        )

    semantic = [candidate(1, 0.9), candidate(2, 0.8), candidate(3, 0.1)]
    keyword = [candidate(3, keyword=1.0), candidate(2, keyword=0.5)]
    results = hybrid_rank(semantic, keyword, top_k=3, semantic_weight=0.6, keyword_weight=0.4)
    assert [result.chunk_id for result in results] == [2, 1, 3]
    assert results[0].score == pytest.approx(0.725)
    assert results[1].score == pytest.approx(0.6)
    assert results[2].score == pytest.approx(0.4)
    assert hybrid_rank(semantic, keyword, top_k=3, min_score=0.7)[0].chunk_id == 2
    assert len(hybrid_rank(semantic, keyword, top_k=3, min_score=0.7)) == 1
    assert len(hybrid_rank(semantic, keyword, top_k=1)) == 1


def test_ingestion_deduplication_metadata_and_stats(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    store = KnowledgeStore(config.knowledge_db)
    ingestion = KnowledgeIngestion(config, store, ToyEmbeddings())
    try:
        first = ingestion.ingest_document(DOCS[0])
        assert first.status == "ingested"
        assert first.chunks >= 1
        assert first.doc_id
        duplicate = ingestion.ingest_document(DOCS[0])
        assert duplicate.status == "duplicate"
        assert duplicate.doc_id == first.doc_id
        too_short = ingestion.ingest_document(LoadedDocument(title="Tiny", text="Too short"))
        assert too_short.status == "failed"
        stats = store.stats()
        assert stats["documents"] == 1
        assert stats["chunks"] == first.chunks
        assert stats["categories"] == {"Science": 1}
        assert stats["embedding_models"] == ["toy-test-embeddings"]
        documents = store.list_documents()
        assert documents[0]["title"] == "Photosynthesis"
        assert documents[0]["license"] == "CC0-1.0"
        assert documents[0]["url"] == "local://photosynthesis"
        logs = store.recent_logs(10)
        assert any(item["status"] == "success" for item in logs)
        assert any(item["status"] == "duplicate" for item in logs)
        assert any(item["status"] == "failed" for item in logs)
    finally:
        store.close()


def test_ingest_path_and_duplicate_detection(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    store = KnowledgeStore(config.knowledge_db)
    ingestion = KnowledgeIngestion(config, store, ToyEmbeddings())
    try:
        batch = ingestion.ingest_path(
            PROJECT_ROOT / "datasets" / "seed", source_name="Seed notes", license="CC0-1.0", category="Seed"
        )
        assert batch.ingested == 4
        assert batch.failed == 0
        assert batch.chunks >= 5
        again = ingestion.ingest_path(
            PROJECT_ROOT / "datasets" / "seed", source_name="Seed notes", license="CC0-1.0", category="Seed"
        )
        assert again.ingested == 0
        assert again.duplicates == 4
        missing = ingestion.ingest_path(tmp_path / "does-not-exist")
        assert missing.failed == 1
        url_result = ingestion.ingest_url("https://example.org/article")
        assert url_result.status == "failed"
        assert "Internet access is disabled" in url_result.message
    finally:
        store.close()


def test_keyword_and_semantic_search_and_cache_invalidation(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    store = KnowledgeStore(config.knowledge_db)
    toy = ToyEmbeddings()
    ingestion = KnowledgeIngestion(config, store, toy)
    try:
        for document in DOCS:
            assert ingestion.ingest_document(document).status == "ingested"
        keyword_hits = store.keyword_search("chlorophyll chloroplasts", limit=5)
        assert keyword_hits
        assert keyword_hits[0].title == "Photosynthesis"
        weird = store.keyword_search('python" OR "missing" -- ; DROP TABLE documents;', limit=5)
        assert all(isinstance(hit.title, str) for hit in weird)
        assert store.keyword_search("   !! ?? ", limit=5) == []
        semantic_hits = store.semantic_search(toy.embed_query("Guido created a programming language"), limit=5)
        assert semantic_hits[0].title == "Python language"
        assert 0.0 < semantic_hits[0].semantic_score <= 1.0
        with pytest.raises(Exception, match="dimension mismatch"):
            store.semantic_search(np.ones(3, dtype=np.float32), limit=5)
        # Cache must be invalidated after adding a fourth document.
        extra = LoadedDocument(
            title="SQLite FTS5",
            text="SQLite FTS5 is a full-text search index for the SQLite embedded database engine. BM25 ranks matches.",
            source_name="Test docs",
            license="CC0-1.0",
        )
        assert ingestion.ingest_document(extra).status == "ingested"
        new_hits = store.semantic_search(toy.embed_query("SQLite database full text index"), limit=5)
        assert new_hits[0].title == "SQLite FTS5"
    finally:
        store.close()


def test_hybrid_retriever_context_and_citations(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    store = KnowledgeStore(config.knowledge_db)
    toy = ToyEmbeddings()
    ingestion = KnowledgeIngestion(config, store, toy)
    retriever = Retriever(store, toy, config.retrieval, config.ui)
    try:
        for document in DOCS:
            ingestion.ingest_document(document)
        results = retriever.search("Which gas do plants absorb and release during photosynthesis?")
        assert results
        assert results[0].title == "Photosynthesis"
        assert results[0].score > 0.5
        assert retriever.last_latency_seconds is not None
        context, sources = retriever.build_context(results)
        assert "BEGIN" not in context
        assert "[S1] Title: Photosynthesis" in context
        assert "License: CC0-1.0" in context
        assert "URL: local://photosynthesis" in context
        assert sources[0]["citation_id"] == "S1"
        assert sources[0]["title"] == "Photosynthesis"
        assert sources[0]["license"] == "CC0-1.0"
        assert sources[0]["snippet"]
        lines = format_source_lines(sources)
        assert any("[S1] Photosynthesis" in line for line in lines)
        metrics = citation_metrics("Plants release oxygen [S1].", sources)
        assert metrics["has_citation"] is True
        assert metrics["all_citations_valid"] is True
        assert citation_metrics("See [S9].", sources)["invalid"] == ["S9"]
        assert extract_citations("[S2] then [S2] and [S1]") == ["S2", "S1"]
    finally:
        store.close()


def test_retrieval_context_respects_character_budget(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    config.retrieval.max_context_chars = 800
    store = KnowledgeStore(config.knowledge_db)
    toy = ToyEmbeddings()
    ingestion = KnowledgeIngestion(config, store, toy)
    retriever = Retriever(store, toy, config.retrieval, config.ui)
    try:
        for index in range(4):
            ingestion.ingest_document(
                LoadedDocument(
                    title=f"Long document {index}",
                    text=("Python programming language and readable code. " * 60) + f" Marker {index}.",
                    source_name="tests",
                    license="CC0-1.0",
                )
            )
        results = retriever.search("Python programming language")
        context, sources = retriever.build_context(results, max_chars=800)
        assert len(context) <= 800 + 20
        assert len(sources) >= 1
        labels = [source["citation_id"] for source in sources]
        assert labels == [f"S{index}" for index in range(1, len(labels) + 1)]
        assert all(f"[{label}]" in context for label in labels)
    finally:
        store.close()


def test_source_manager_rejects_invalid_definitions(tmp_path: Path) -> None:
    sources_file = tmp_path / "sources.json"
    sources_file.write_text(
        json.dumps(
            {
                "update_sources": [
                    {
                        "id": "x",
                        "name": "X",
                        "type": "feed",
                        "url": "file:///etc/passwd",
                        "license": "x",
                        "category": "x",
                    }
                ],
                "local_sources": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SourceError, match="http or https"):
        SourceManager(sources_file)
    bad_local = tmp_path / "local.json"
    bad_local.write_text(
        json.dumps(
            {
                "update_sources": [],
                "local_sources": [
                    {"id": "x", "name": "X", "type": "local", "path": "../outside", "license": "x", "category": "x"}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SourceError, match="relative"):
        SourceManager(bad_local)
    project_sources = SourceManager(PROJECT_ROOT / "datasets" / "sources.json")
    assert project_sources.get_update_source("wikipedia_featured").license == "CC BY-SA 4.0"
    assert project_sources.get_local_source("helios_seed").path == "datasets/seed"
    with pytest.raises(SourceError, match="Unknown"):
        project_sources.get_update_source("missing")


def test_fastembed_wrapper_rejects_empty_query(tmp_path: Path) -> None:
    embedder = FastEmbedEmbeddings("BAAI/bge-small-en-v1.5", tmp_path / "cache", dimension=384)
    with pytest.raises(EmbeddingError):
        embedder.embed_query("   ")
    assert embedder.embed_passages([]) == []


@pytest.mark.integration
@pytest.mark.skipif(not integration_enabled(), reason="Set HELIOS_RUN_INTEGRATION=1 to run integration tests")
def test_real_embedding_model_semantic_search(tmp_path: Path) -> None:
    cache_dir = PROJECT_ROOT / "data" / "models" / "embeddings"
    if not cache_dir.is_dir():
        pytest.skip("Embedding model cache is missing from data/models/embeddings")
    from core.hardware import detect_hardware
    from knowledge.embeddings import FastEmbedEmbeddings as RealFastEmbed

    config = make_test_config(tmp_path)
    hardware = detect_hardware()
    assert hardware.ram_total_mb > 0
    embedder = RealFastEmbed(config.embedding.model, cache_dir, dimension=config.embedding.dimension)
    query_vector = embedder.embed_query("Which gas do plants release during photosynthesis?")
    assert query_vector.shape == (384,)
    assert float(np.linalg.norm(query_vector)) == pytest.approx(1.0, rel=1e-4)
    store = KnowledgeStore(config.knowledge_db)
    try:
        ingestion = KnowledgeIngestion(config, store, embedder)
        for document in DOCS:
            assert ingestion.ingest_document(document).status == "ingested"
        results = store.semantic_search(query_vector, limit=3)
        assert results[0].title == "Photosynthesis"
        assert results[0].semantic_score is not None and results[0].semantic_score > 0.4
    finally:
        store.close()
