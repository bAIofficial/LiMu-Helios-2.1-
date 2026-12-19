# Database

LiMu Helios 2.1 uses two local SQLite databases created at runtime under the data directory (`data/` by default). **No database files are committed**; the folder exists to document the schema and storage model.

## Knowledge database: `data/knowledge.db`

Opened by `knowledge/vector_store.py`.

| Table | Purpose |
|---|---|
| `documents` | One row per imported document: id, title, source name, URL, license, category, language, publication date, import date, content hash, metadata, chunk count |
| `chunks` | Chunk text, document id, index, and embedding vector bytes for semantic search |
| `ingestion_log` | Import/update history: timestamp, action, status, source, title, chunk count, message |
| `chunks_fts` | SQLite FTS5 virtual table over chunk text and title (unicode61, diacritics removed) for BM25 keyword search |

- Semantic search is exact cosine similarity over a NumPy matrix loaded from `chunks`; vectors are normalized. No external vector database is required.
- If FTS5 is unavailable in the local SQLite build, keyword search falls back to `LIKE` and `/knowledge stats` reports the fallback.
- Writes for a document and its chunks happen in one transaction; failures roll back and are logged.
- Deleting `data/knowledge.db` (and its `-wal`/`-shm` companions) resets knowledge; re-import as needed.

## Memory database: `data/helios.db`

Opened by `core/memory.py` when `memory.enabled` is true.

| Table | Purpose |
|---|---|
| `sessions` | Conversation sessions: id, title, created/updated timestamps |
| `messages` | Session messages: role, content, JSON-encoded sources, timestamp |
| `preferences` | Optional persistent key/value preferences |

- Sessions and messages are local-only. Persistent memory can be disabled in config; Helios then keeps history in memory for the current process only.
- `/backup` writes a consistent copy to `data/backups/memory-<timestamp>.db` using SQLite's online backup API and verifies integrity. `/restore <file>` confirms, validates and replaces the live database safely.
- Conversation export creates Markdown or JSON under `data/exports/`; JSON exports can be re-imported.

## Others

- `data/model_state.json` stores the active model id chosen via `/model switch`.
- `data/models/embeddings/` caches the fastembed ONNX embedding model.
- `data/logs/`, `data/reports/`, `data/exports/`, `data/backups/` hold generated artifacts.

## Location and backup

Override the data root with `HELIOS_DATA_DIR=data` (or `paths.data_dir` in config). Back up the whole data folder if you want to preserve knowledge, conversations and preferences; back up only `knowledge.db` and `helios.db` if you want just the databases. All of `data/` is gitignored.
