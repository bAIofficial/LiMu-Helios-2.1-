"""SQLite knowledge store: documents, chunks, embeddings and FTS5 keyword index."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.logging import get_logger

log = get_logger("knowledge.store")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


class KnowledgeStoreError(RuntimeError):
    """Raised when the local knowledge database cannot complete an operation."""


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    source_name: str
    url: str
    license: str
    category: str
    language: str
    publication_date: str | None
    import_date: str
    content_hash: str
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkCandidate:
    chunk_id: int
    doc_id: str
    chunk_index: int
    text: str
    title: str
    source_name: str
    url: str
    license: str
    category: str
    language: str
    publication_date: str | None
    import_date: str
    semantic_score: float | None = None
    keyword_score: float | None = None


class KnowledgeStore:
    """Local SQLite storage for retrieval-augmented generation.

    Embeddings are stored as float32 BLOBs. Semantic search is an exact cosine
    scan over a cached numpy matrix; keyword search uses SQLite FTS5 with BM25
    ranking. Both are local and require no server process.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        self._cache_ids: np.ndarray | None = None
        self._cache_matrix: np.ndarray | None = None
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT NOT NULL DEFAULT '',
                source_name TEXT NOT NULL,
                license TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'General',
                language TEXT NOT NULL DEFAULT 'en',
                publication_date TEXT,
                import_date TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                char_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding_dim INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                UNIQUE(doc_id, chunk_index)
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE TABLE IF NOT EXISTS ingestion_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                status TEXT NOT NULL,
                source TEXT,
                title TEXT,
                doc_id TEXT,
                chunks INTEGER NOT NULL DEFAULT 0,
                message TEXT
            );
            """
        )
        try:
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, title, tokenize='unicode61 remove_diacritics 2')"
            )
            self._fts_enabled = True
        except sqlite3.OperationalError as exc:  # pragma: no cover - depends on SQLite build
            self._fts_enabled = False
            log.warning("SQLite FTS5 is unavailable; using LIKE keyword fallback: %s", exc)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def fts_enabled(self) -> bool:
        return self._fts_enabled

    def _now(self) -> str:
        return datetime.now(UTC).isoformat(timespec="seconds")

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache_ids = None
            self._cache_matrix = None

    def find_document_by_hash(self, content_hash: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT id FROM documents WHERE content_hash = ?", (content_hash,)).fetchone()
        return str(row["id"]) if row else None

    def add_document(
        self,
        document: DocumentRecord,
        chunks: list[str],
        embeddings: list[np.ndarray],
        *,
        embedding_model: str,
    ) -> str:
        if not chunks or len(chunks) != len(embeddings):
            raise KnowledgeStoreError("Chunk and embedding counts must match and be non-empty.")
        arrays = [np.asarray(vector, dtype=np.float32).reshape(-1) for vector in embeddings]
        dimension = arrays[0].shape[0]
        if dimension == 0 or any(array.shape[0] != dimension for array in arrays):
            raise KnowledgeStoreError("All embeddings for a document must have the same non-zero dimension.")
        if any(not np.all(np.isfinite(array)) for array in arrays):
            raise KnowledgeStoreError("Embeddings contain non-finite values.")
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    """
                    INSERT INTO documents(id, title, url, source_name, license, category, language,
                                          publication_date, import_date, content_hash, char_count, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document.doc_id,
                        document.title,
                        document.url,
                        document.source_name,
                        document.license,
                        document.category,
                        document.language,
                        document.publication_date,
                        document.import_date,
                        document.content_hash,
                        document.char_count,
                        json.dumps(document.metadata, ensure_ascii=False, default=str),
                    ),
                )
                for index, (text, vector) in enumerate(zip(chunks, arrays, strict=True)):
                    cursor = self._conn.execute(
                        """
                        INSERT INTO chunks(doc_id, chunk_index, text, embedding, embedding_model, embedding_dim, word_count)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            document.doc_id,
                            index,
                            text,
                            vector.astype("<f4").tobytes(),
                            embedding_model,
                            dimension,
                            len(text.split()),
                        ),
                    )
                    if self._fts_enabled:
                        self._conn.execute(
                            "INSERT INTO chunks_fts(rowid, text, title) VALUES (?, ?, ?)",
                            (int(cursor.lastrowid or 0), text, document.title),
                        )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise KnowledgeStoreError(f"Document already exists or has duplicate data: {exc}") from exc
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise KnowledgeStoreError(f"Cannot store document: {exc}") from exc
            self.invalidate_cache()
        return document.doc_id

    def _candidate_from_row(self, row: sqlite3.Row, **scores: float | None) -> ChunkCandidate:
        data = dict(row)
        return ChunkCandidate(
            chunk_id=int(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            chunk_index=int(data["chunk_index"]),
            text=str(data["text"]),
            title=str(data["title"]),
            source_name=str(data["source_name"]),
            url=str(data["url"] or ""),
            license=str(data["license"]),
            category=str(data["category"]),
            language=str(data["language"]),
            publication_date=data["publication_date"],
            import_date=str(data["import_date"]),
            semantic_score=scores.get("semantic_score"),
            keyword_score=scores.get("keyword_score"),
        )

    _BASE_SELECT = """
        SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.text, d.title, d.source_name, d.url,
               d.license, d.category, d.language, d.publication_date, d.import_date
        FROM chunks c JOIN documents d ON d.id = c.doc_id
    """

    def chunk_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"]) if row else 0

    def _load_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cache_ids is not None and self._cache_matrix is not None:
            return self._cache_ids, self._cache_matrix
        with self._lock:
            rows = self._conn.execute("SELECT id, embedding, embedding_dim FROM chunks ORDER BY id").fetchall()
        if not rows:
            self._cache_ids = np.zeros((0,), dtype=np.int64)
            self._cache_matrix = np.zeros((0, 0), dtype=np.float32)
            return self._cache_ids, self._cache_matrix
        ids: list[int] = []
        vectors: list[np.ndarray] = []
        dimension = int(rows[0]["embedding_dim"])
        for row in rows:
            blob = row["embedding"]
            vector = np.frombuffer(blob, dtype="<f4")
            if vector.shape[0] != dimension or vector.shape[0] != int(row["embedding_dim"]):
                raise KnowledgeStoreError(f"Corrupt embedding stored for chunk {row['id']}.")
            ids.append(int(row["id"]))
            vectors.append(vector.astype(np.float32))
        self._cache_ids = np.asarray(ids, dtype=np.int64)
        self._cache_matrix = np.vstack(vectors).astype(np.float32)
        return self._cache_ids, self._cache_matrix

    def semantic_search(self, query_embedding: np.ndarray, limit: int = 30) -> list[ChunkCandidate]:
        if limit < 1:
            return []
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] == 0 or not np.all(np.isfinite(query)):
            raise KnowledgeStoreError("Query embedding is empty or invalid.")
        ids, matrix = self._load_matrix()
        if ids.shape[0] == 0:
            return []
        if matrix.shape[1] != query.shape[0]:
            raise KnowledgeStoreError(
                f"Embedding dimension mismatch: database has {matrix.shape[1]} dimensions, "
                f"query has {query.shape[0]}. Re-import documents with the configured embedding model."
            )
        query_norm = float(np.linalg.norm(query))
        if query_norm <= 0:
            raise KnowledgeStoreError("Query embedding has zero length.")
        scores = matrix @ (query / query_norm)
        top = min(limit, ids.shape[0])
        order = np.argsort(-scores, kind="stable")[:top]
        selected_ids = [int(ids[index]) for index in order]
        score_by_id = {int(ids[index]): float(scores[index]) for index in order}
        placeholders = ",".join("?" for _ in selected_ids)
        with self._lock:
            rows = self._conn.execute(f"{self._BASE_SELECT} WHERE c.id IN ({placeholders})", selected_ids).fetchall()
        candidates = [self._candidate_from_row(row, semantic_score=score_by_id[int(row["chunk_id"])]) for row in rows]
        candidates.sort(key=lambda item: -float(item.semantic_score or 0.0))
        return candidates

    def _fts_query_tokens(self, query: str) -> list[str]:
        tokens: list[str] = []
        seen: set[str] = set()
        for token in _TOKEN_RE.findall(query)[:16]:
            lowered = token.lower()
            if lowered not in seen:
                seen.add(lowered)
                tokens.append(token)
        return tokens

    def keyword_search(self, query: str, limit: int = 30) -> list[ChunkCandidate]:
        tokens = self._fts_query_tokens(query)
        if not tokens or limit < 1:
            return []
        with self._lock:
            if not self._fts_enabled:
                likes = " OR ".join("c.text LIKE ? ESCAPE '\\' COLLATE NOCASE" for _ in tokens)
                params: list[Any] = [f"%{token}%" for token in tokens] + [limit]
                rows = self._conn.execute(f"{self._BASE_SELECT} WHERE ({likes}) LIMIT ?", params).fetchall()
                return [
                    self._candidate_from_row(row, keyword_score=1.0 / (rank + 1.0)) for rank, row in enumerate(rows)
                ]
            match_expression = " OR ".join(f'"{token}"' for token in tokens)
            try:
                rows = self._conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.text, d.title, d.source_name, d.url,
                           d.license, d.category, d.language, d.publication_date, d.import_date,
                           bm25(chunks_fts) AS bm25_rank
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    JOIN documents d ON d.id = c.doc_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25_rank ASC
                    LIMIT ?
                    """,
                    (match_expression, limit),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                raise KnowledgeStoreError(f"Keyword search failed: {exc}") from exc
        return [self._candidate_from_row(row, keyword_score=1.0 / (rank + 1.0)) for rank, row in enumerate(rows)]

    def log_ingestion(
        self,
        *,
        action: str,
        status: str,
        source: str = "",
        title: str = "",
        doc_id: str | None = None,
        chunks: int = 0,
        message: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingestion_log(timestamp, action, status, source, title, doc_id, chunks, message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (self._now(), action, status, source, title, doc_id, chunks, message[:2000]),
            )
            self._conn.commit()

    def recent_logs(self, limit: int = 10, action: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if action:
                rows = self._conn.execute(
                    "SELECT * FROM ingestion_log WHERE action = ? ORDER BY id DESC LIMIT ?", (action, limit)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM ingestion_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def list_documents(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.id, d.title, d.source_name, d.url, d.license, d.category, d.language,
                       d.publication_date, d.import_date, d.char_count,
                       (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count
                FROM documents d ORDER BY d.import_date DESC, d.rowid DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def db_size_bytes(self) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(self.db_path) + suffix)
            if path.is_file():
                total += path.stat().st_size
        return total

    def stats(self) -> dict[str, Any]:
        with self._lock:
            documents = int(self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"])
            chunks = int(self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])
            categories = {
                str(row["category"]): int(row["n"])
                for row in self._conn.execute(
                    "SELECT category, COUNT(*) AS n FROM documents GROUP BY category ORDER BY n DESC"
                ).fetchall()
            }
            models = [
                str(row["embedding_model"])
                for row in self._conn.execute(
                    "SELECT DISTINCT embedding_model FROM chunks ORDER BY embedding_model"
                ).fetchall()
            ]
            last_import = self._conn.execute(
                "SELECT timestamp, title, status FROM ingestion_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return {
            "documents": documents,
            "chunks": chunks,
            "categories": categories,
            "embedding_models": models,
            "db_path": str(self.db_path),
            "db_size_bytes": self.db_size_bytes(),
            "fts_enabled": self._fts_enabled,
            "last_log": dict(last_import) if last_import else None,
        }

    def reset(self) -> None:
        """Delete all stored documents and chunks. Ingestion logs are kept."""
        with self._lock:
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM documents")
            if self._fts_enabled:
                self._conn.execute("DELETE FROM chunks_fts")
            self._conn.commit()
            self.invalidate_cache()
