# Detailed Architecture

This document goes deeper than [ARCHITECTURE.md](../ARCHITECTURE.md): module contracts, data flow inside the engine, retrieval math, persistence schemas, error handling and extension rules.

## 1. `core/`

### `configuration.py`

`load_config(config_path=None, *, root=PROJECT_ROOT, use_env=True)`:

1. Reads `.env` (if present) without overriding already-set environment variables.
2. Loads `config/config.yaml` or `HELIOS_CONFIG`.
3. Resolves relative paths against the project root.
4. Applies environment overrides: `HELIOS_DATA_DIR`, `HELIOS_MODELS_DIR`, `HELIOS_RUNTIME_DIR`, `HELIOS_RUNTIME`, `HELIOS_PORT`, `HELIOS_THREADS`, `HELIOS_INTERNET_ENABLED`, `HELIOS_LOG_LEVEL`.
5. Validates ranges, model ids and logging levels; raises `ConfigError` with a readable message.

Settings are dataclasses grouped by subsystem: `ModelConfig`, `HeliosRuntimeConfig`, `ServerConfig`, `GenerationConfig`, `EmbeddingConfig`, `RetrievalConfig`, `MemoryConfig`, `InternetConfig`, `UIConfig`, `LoggingConfig`, wrapped in `AppConfig`. `helios.runtime` defaults to `helios` (native PyTorch checkpoint); `llama` selects Qwen GGUF models through llama.cpp. `ensure_directories()` creates writable directories under the data root.

### `hardware.py`

- `detect_hardware()` uses `psutil` for CPU/RAM and `nvidia-smi` for GPU name, total/free VRAM and driver. It never requires a GPU.
- `runtime_available(root, variant)` checks for `llama-server.exe` (Windows) or `llama-server` (Linux) under `runtime/llama/{cpu,cuda}/`.
- `create_memory_plan(...)` computes `MemoryPlan` from registry metadata (file size, layer count, KV-cache MB per 4096 tokens, runtime overhead) and hardware limits. It decides a backend (`cuda` when requested/auto and usable, otherwise `cpu`), chooses how many layers to offload, estimates RAM/VRAM needs and returns warnings such as "does not fit; will use CPU" or "may be tight".
- Layer offload sizing is proportional to estimated weights + KV cache for the configured context, bounded by layer count and free VRAM with headroom. `llama.cpp` may still keep one layer on CPU; Helios reports what the server log says.
- `choose_threads()` selects logical cores minus one, bounded by config, unless overridden.

### `download.py` and `model_manager.py`

`download_file()` streams HTTP downloads to `.part` files, supports resume with `Range` when the server allows it, retries transient failures and verifies byte size. Model downloads additionally verify SHA-256 against `models/registry.json`.

`ModelManager` exposes the registry, active model id (persisted in `data/model_state.json`), `file_status()`, `installed()`, `plan_for()` and `set_active_model()`. The engine owns loading; the manager owns metadata and files.

### `inference.py` — `LlamaServerBackend`

Lifecycle:

1. `load()` validates executable and model file, picks a free loopback port, opens `data/logs/llama-server.log`, and spawns `llama-server` with:
   - `-m <model>`, `-c <context>`, `-t <threads>`, `-b <batch>`, `-ngl <layers>`, `-fa on`, `--jinja`, `--no-webui`, `--host 127.0.0.1`, `--port <port>`, `-lv 4`.
   - On Windows, subprocess creation uses `CREATE_NO_WINDOW` to avoid a console flash.
2. Polls `/health` until ready or timeout; on failure reads the tail of the server log and raises `InferenceError`.
3. Parses the server log for `offloaded N/M layers to GPU` and `CUDA0 model buffer size = ... MiB` into `BackendInfo`.

Generation:

- `chat_stream(messages, params)` POSTs to `/v1/chat/completions` with `stream: true`, `stream_options: {"include_usage": true}`, temperature/top_p/top_k/repeat_penalty/max_tokens/seed.
- Parses server-sent events; yields content deltas; records time to first token and overall duration.
- Final `GenerationMetrics` prefer usage-reported token counts (`token_source="usage"`); if unavailable, it falls back to stream chunk counts and labels that honestly.
- `unload()` terminates the process tree, waits with timeout, then kills if needed; it is idempotent and called on `/model switch`, `/exit` and interpreter exit paths.

No llama.cpp runtime is shared between engine instances; tests use separate temporary data dirs and free ports.

### `helios_backend.py` — `HeliosBackend`

Default inference backend for `helios.runtime: helios`.

- `load()` resolves the PyTorch device (`auto|cpu|cuda`), calls `helios_lm.checkpoint.load_checkpoint()` (which verifies the SHA-256 manifest) and loads the BPE tokenizer. Missing PyTorch, checkpoint or tokenizer raises `InferenceError` with a readable message.
- `format_chat_messages()` builds `<|user|>...<|assistant|>` prompts; `fit_chat_prompt()` keeps the full prompt (system prompt, history, user) when it fits. If it does not fit a small context, it drops the system prompt and history, keeps the last user message and cuts it to fit.
- `chat_stream(messages, params)` reserves about half of the model context for the reply (for the 128-token prototype), streams decoded UTF-8 pieces using the KV cache, stops at `<|endoftext|>`, and records real `prompt_tokens`, `completion_tokens`, time to first token and tokens per second (`token_source="helio-stream"`).
- `info()` reports `helios_lm (PyTorch, from scratch)`, device, checkpoint path, real context length and load time; `unload()` drops the model and tokenizer.

### `engine.py` — `HeliosEngine`

State: configuration, knowledge store, memory store, embeddings, retriever, ingestion, updater, model manager, backend, current plan/warnings, performance records, developer-mode flag and last retrieval/response state.

Important methods:

- `initialize(load_model=True)`: opens/validates services, sets up embeddings/retriever lazily, warms up embeddings when chunks exist, and loads the active model if requested. Returns whether a model is loaded.
- `prepare_turn(user_text)`: builds the prompt messages: system identity/instructions, retrieved context (if any), recent history, current user message. Memory/retrieval errors do not crash the turn; they are recorded as warnings/\(last_error\) and the answer proceeds without that source.
- `chat_stream(user_text)`: yields `ChatEvent(kind="sources")`, token events, and a final `done` event carrying `ChatResult` (text, sources, model id, metrics, retrieval seconds, context chars, session id). Saves the turn only after a non-empty complete answer.
- `chat(user_text)`: consumes `chat_stream` and returns `ChatResult`.
- `switch_model(model_id)`: unloads the current backend, loads the target (auto backend), updates active state; a failed switch leaves the previous model unloaded and reports the error. Reloading the previous model with `/model switch <old-id>` recovers.
- `ingest_path`, `ingest_url`, `search_knowledge`, `update_knowledge`: delegate to knowledge components.
- Memory helpers: `new_session`, `switch_session`, `clear_memory(scope)`, `export_conversation`, `import_conversation`, `backup_memory`, `restore_memory`.
- Diagnostics: `diagnostics()` returns only configuration, runtime, hardware plan, backend info, database stats, recent retrieval summary, training output locations and logs — never environment variables. `write_diagnostics()` writes JSON.

### `memory.py` — `MemoryStore`

SQLite tables: `sessions`, `messages` (role, content, JSON sources, created_at), `preferences` (key/value). Foreign keys cascade on session deletion. WAL mode and busy timeout are configured for reliability. When `memory.enabled` is false the engine uses an in-process temporary history list instead and memory commands report that persistence is disabled.

Security/robustness: parameterized SQL only; import validates JSON shape, message roles and size caps; backups use SQLite's online backup API into `data/backups/` and run integrity checks; restore verifies the backup and replaces the live database atomically while closing/reopening connections.

## 2. `knowledge/`

### Ingestion pipeline

`ingest_path` → `document_loader.load_path()` recursively collects supported files (`.txt`, `.md`, `.markdown`, `.rst`, `.html`, `.htm`, `.json`, `.jsonl`, `.pdf`), skipping hidden files/directories and enforcing size limits per file. PDFs use `pypdf` text extraction. JSON/JSONL records use title/content or text fields when present.

`ingest_document`:

1. `clean_text()` normalizes whitespace, removes control characters, strips boilerplate.
2. Computes SHA-256 of cleaned text; an existing document with the same hash is reported as a duplicate (no re-embedding).
3. `chunk_text()` splits into chunks of `retrieval.chunk_size` characters (default 900) with `chunk_overlap` (default 150), preferring sentence/paragraph boundaries and enforcing minimum sizes (chunk size ≥ 100, overlap < size).
4. `embeddings.embed_passages()` computes vectors in batches with a local ONNX model.
5. A single SQLite transaction inserts the document row, chunk rows with vectors and FTS rows; failures roll back the document and are logged to `ingestion_log` with status `failed`.

`ingest_url()` requires `internet.enabled`; validates scheme `http`/`https`, rejects embedded credentials, resolves DNS and blocks private, loopback, link-local, multicast and reserved addresses (including IPv4-mapped IPv6), revalidates redirect targets, enforces a size limit and content-type filter, and converts HTML to text.

### Storage

`data/knowledge.db` tables:

- `documents` — id (content hash prefix), title, source_name, url, license, category, language, publication_date, import_date, content_hash, metadata JSON, chunk count.
- `chunks` — id, doc_id, chunk index, text, token/char metadata, embedding vector (float32 bytes).
- `ingestion_log` — timestamp, action, status, source, title, chunks, message; powers `/knowledge stats` last-entry and update history.
- `chunks_fts` — FTS5 virtual table over chunk text and title using `unicode61 remove_diacritics 2`.

The `KnowledgeStore` guards access with a reentrant lock. Embeddings are loaded into a NumPy matrix for exact cosine similarity; no approximate index is used, so results are deterministic for a given database. If FTS5 is missing, keyword search falls back to `LIKE` and stats report the fallback.

### Retrieval and ranking

`Retriever.search(query)`:

1. Embeds the query with the same local embedding model as passages (vectors are L2-normalized; cosine = dot product).
2. Semantic candidates: top `candidate_k` chunks above `retrieval.min_score` (annotated with raw cosine).
3. Keyword candidates: top `candidate_k` by BM25/FTS rank with reciprocal-rank keyword score.
4. `hybrid_rank()` merges by chunk id:
   - semantic scores are min-max normalized across the merged candidate set when there is spread; otherwise clamped raw value;
   - keyword scores use reciprocal rank `1/(rank+1)` or provided score;
   - combined score = `semantic_weight * semantic_norm + keyword_weight * keyword_norm` (defaults 0.65 / 0.35);
   - candidates below `min_score` are dropped; top `top_k` returned.
5. Context passages are deduplicated and capped by `retrieval.max_context_chars`; each receives a `[S#]` label.

`citations.py` extracts `[S#]` markers from answers, validates that cited labels exist in the retrieved sources, and builds source lines with license and URL. `/sources` shows all retrieved sources, not only cited ones.

### Recent update system (`recent.py`)

Sources are declared in `datasets/sources.json`. `feed` sources parse RSS 2.0 and Atom; `wikipedia` sources call the MediaWiki API for category members and plain-text extracts. Items are filtered by `max_age_days` when dates exist, capped by `max_items_per_source`, ingested individually with content-hash deduplication, and logged. Failures in one item/source do not abort the rest; `scripts/update_knowledge.py` exits non-zero when a selected source fails. HTTP uses the configured user agent with timeouts and response-size limits.

Known observed limitation: from the development network, Wikimedia returned HTTP 403 to the Python client ("Please respect our robot policy"). The failure is shown to the user and logged. The XML dump importer is the offline alternative.

## 3. `helios_lm/` — from-scratch model

- `config.py`: model presets `prototype` (1,721,664 parameters), `100m`, `300m`, `500m`, `1b` and `final` (1,677,854,720), with analytic and meta-device parameter checks.
- `model.py`: decoder-only Transformer with RMSNorm, RoPE, grouped-query causal attention, SwiGLU, tied embeddings, KV-cache incremental generation, streaming sampling (`stream_generate`) and parameter verification helpers.
- `tokenizer.py`: byte-level BPE tokenizer trained on the corpus, with special tokens `<|pad|>`, `<|endoftext|>`, `<|user|>`, `<|assistant|>` and chat prompt/example formatting.
- `data.py`: resumable downloads, SHA-256 records, English filtering, cleaning, deduplication, incremental tokenization into versioned `uint16` shards and `prepare-sft` for instruction data.
- `train.py`: AdamW, cosine schedule with warmup, gradient clipping/accumulation, optional AMP and gradient checkpointing, validation, JSONL logs, checkpoint save/resume/init-from and final summary.
- `checkpoint.py`: weights, optimizer state, training state, config, tokenizer and SHA-256 manifest with tamper detection.
- `evaluate.py`, `generate.py`: held-out loss/perplexity/accuracy, sample generations and a CLI for plain or chat-formatted prompts.

See [HELIOS_FROM_SCRATCH.md](HELIOS_FROM_SCRATCH.md) for real measurements and limits. The separate `training/` pipeline below is LoRA fine-tuning on Hugging Face models, not from-scratch pretraining.

## 4. `training/`

- `clean_dataset.py`: `normalize_record()` supports `messages` (user/assistant must alternate starting with user), `instruction`/`input`/`output`, `prompt`/`response`, `user`/`assistant`. `clean_records()` drops invalid, too-short and duplicate records and returns counts plus first errors.
- `prepare_dataset.py`: deterministic shuffle with seed, validation ratio in `[0, 1)`, writes `train.jsonl`, `validation.jsonl` and a manifest.
- `tokenize.py`: applies the tokenizer's chat template when available (fallback to a simple user/assistant transcript), returns input ids, attention mask and labels, and computes length statistics. Note: the module lives in `training/` and must not shadow Python's stdlib `tokenize`; entry scripts remove their own directory from `sys.path` before importing standard-library modules.
- `finetune.py`: loads Hugging Face `AutoModelForCausalLM` (LoRA in fp32/fp16/bf16, or QLoRA with `BitsAndBytesConfig` when CUDA + bitsandbytes exist), attaches PEFT LoRA adapters, trains with `Trainer` and `TrainingArguments`, supports gradient checkpointing and resume-from-checkpoint, saves `adapter/`, `tokenizer/` and a manifest with measured metrics and package versions. `warmup_steps` is computed from `warmup_ratio` for compatibility with newer Transformers.
- `evaluate.py`: modes `benchmark`, `retrieval`, `generation`, `adapter`. Retrieval evaluation creates a temporary database from `datasets/eval/retrieval_corpus.jsonl` using the configured embedder and scores expected-title hits. Generation evaluation uses real engine responses and keyword groups. Adapter evaluation computes token-level cross-entropy and perplexity on validation data.

## 5. `terminal/`, `monitoring/`, `scripts/`

- `CommandDispatcher` maps slash commands to handlers, catches expected errors (`EngineError`, `ModelError`, `MemoryError`, `InferenceError`, `SourceError`, `UpdateError`, `ConfigError`, `OSError`) and prints readable messages. It never crashes the loop for user mistakes.
- `render_response()` consumes `ChatEvent`s, streams tokens (unless `ui.stream` is false), prints a footer with completion tokens, tokens/s, elapsed time, retrieval latency and source count, and prints the numbered source list when `ui.show_sources` is true. Partial answers interrupted by Ctrl+C are not saved.
- `monitoring/system_stats.py` takes on-demand `psutil`/`nvidia-smi` snapshots; `performance.py` keeps last-generation/retrieval records in memory for `/stats`. No polling thread runs in the background.
- `scripts/setup_runtime.py` downloads the pinned llama.cpp release assets for the platform, verifies sizes, extracts safely (zip-slip guarded) and installs CPU/CUDA variants. `scripts/verify_installation.py` runs deterministic checks. `scripts/smoke_test.py` runs a real inference check.

## 6. Error handling and invariants

- Missing model/checkpoint/runtime: the terminal starts in "READY WITHOUT MODEL" mode and explains exactly what to install or configure (`helios.checkpoint` for native Helios, `scripts/download_model.py` for Qwen); commands that do not need a model still work.
- Retrieval failure during chat degrades gracefully to model-only answers and tells the user.
- Memory disabled: no database writes; chat works with in-process history.
- No silent exception swallowing in user-facing paths; background failures are logged and reflected in status.
- Tests use temporary data directories, fake backends/embeddings for unit tests, and real assets only when `HELIOS_RUN_INTEGRATION=1`.
- No claim of training, benchmark or evaluation is generated without a real run; reports are timestamped JSON files produced by the run itself.

## 7. Extension guidelines

- Keep model management separate from knowledge: new inference engines should implement the same load/chat_stream/unload/info contract as `HeliosBackend` and `LlamaServerBackend`.
- Add dataset loaders in `knowledge/document_loader.py` and register suffixes in `TEXT_SUFFIXES`.
- Add update source types in `knowledge/recent.py` plus validation in `SourceManager`.
- New training parameters belong in `training/training_config.yaml` and the `load_training_config` validation table; update docs and manifests.
- Any new third-party source needs license/URL metadata in `datasets/sources.json` and `DATA_SOURCES.md`.
