# Architecture — LiMu Helios 2.1

LiMu Helios 2.1 separates inference, knowledge, memory, training, monitoring and the terminal UI so that each part can be replaced or extended without rewriting the others. This file is the overview; [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes modules, data flows and invariants in detail.

## System context

```
                         +-----------------------------+
                         |      Terminal interface     |
                         | terminal/interface.py       |
                         | terminal/commands.py        |
                         +--------------+--------------+
                                        |
                                        v
                         +-----------------------------+
                         |        HeliosEngine         |
                         | core/engine.py              |
                         +--+--------+--------+--------+
                            |        |        |
          +-----------------+        |        +-------------------+
          v                          v                            v
+-----------------------------+  +--------------------+   +---------------------+
| Inference (default)         |  |  Knowledge / RAG   |   |  Local memory       |
| core/helios_backend.py      |  |  retriever.py      |   |  core/memory.py     |
| helios_lm/ (PyTorch,        |  |  vector_store.py   |   |  data/helios.db     |
| trained from scratch)       |  |  embeddings.py     |   +---------------------+
| checkpoint: models/helios/  |  |  data/knowledge.db |
+-----------------------------+  +--------------------+   +---------------------+
| Inference (optional, llama) |            ^
| llama-server.exe on         |            |
| 127.0.0.1 (Qwen GGUF)       |   datasets/ + imported files/URLs
| core/inference.py,          |
| core/model_manager.py       |
| runtime/llama/{cpu,cuda}    |
+-----------------------------+

  Separate trainer: helios_lm/  (data -> tokenizer -> train -> evaluate -> checkpoints)
  Separate pipeline: training/  (clean -> split -> tokenize -> LoRA/QLoRA -> evaluate)
  Separate observers: monitoring/ (psutil + nvidia-smi snapshots), scripts/, terminal/
```

## Components

| Area | Modules | Responsibility |
|---|---|---|
| Configuration | `core/configuration.py` | Dataclasses for model, server, generation, embedding, retrieval, memory, internet, UI and logging settings; YAML + optional `.env`/environment overrides; directory bootstrap |
| Hardware | `core/hardware.py` | CPU/RAM/NVIDIA detection, runtime discovery, thread selection, memory planning and GPU-layer sizing |
| Model management | `core/model_manager.py`, `core/download.py`, `models/registry.json` | Registry, size/SHA-256 verification, resumable downloads, active model state and per-model plans |
| Native inference | `core/helios_backend.py`, `helios_lm/*` | Loads a Helios from-scratch PyTorch checkpoint, fits prompts to its context, streams tokens with real metrics. Default runtime (`helios.runtime: helios`) |
| Optional inference | `core/inference.py` | Loopback llama.cpp server subprocess for Qwen GGUF models: health checks, SSE streaming, usage metrics, server-log parsing, clean unload |
| Engine | `core/engine.py` | Orchestration: prepare a turn (memory + retrieval + prompt), stream tokens, save the turn, expose diagnostics, export, backup and model switching |
| Memory | `core/memory.py` | SQLite sessions, messages, sources, preferences, search, export/import and consistent backups |
| Knowledge | `knowledge/*` | Loading, cleaning, chunking, embedding, storage, BM25 + semantic hybrid ranking, citation extraction, imports and optional recent updates |
| Terminal | `terminal/*` | Banner and real startup checks, streaming renderer with token/speed footer, 25 slash commands, formatting |
| Monitoring | `monitoring/*` | Real CPU/RAM/GPU/VRAM snapshots on demand and in-process performance history |
| Training | `training/*` | Dataset cleaning/splitting, tokenization, LoRA/QLoRA trainer with checkpoints and resume, evaluation and manifests |
| Scripts | `scripts/*` | Runtime setup, model download, verification, smoke test, source/Wikipedia import and scheduled updates |

## Main data flows

### 1. Startup and model load

1. `main.py` loads configuration (`config/config.yaml`, `.env`, environment overrides).
2. `HeliosEngine` opens the SQLite knowledge and memory databases and detects hardware.
3. `TerminalInterface.startup()` prints the banner and real checks for the active inference engine, GPU/CPU/RAM, knowledge database, memory and embeddings.
4. With the default `helios.runtime: helios`, `load_model()` creates `HeliosBackend` and loads `helios.checkpoint` with PyTorch on the configured device.
5. With `helios.runtime: llama`, `ModelManager.plan_for()` estimates RAM/VRAM and chooses CUDA or CPU, then starts `llama-server.exe` on `127.0.0.1` with a free port, waits for health, and parses the server log. If CUDA startup fails, the engine falls back to CPU when allowed and surfaces a clear warning.

### 2. Grounded chat turn

1. User input reaches `HeliosEngine.prepare_turn()`.
2. Recent conversation turns are loaded from memory (or in-process history when persistent memory is disabled).
3. If the knowledge database has chunks, the retriever embeds the query and combines semantic and keyword candidates.
4. Top passages are formatted as numbered, delimited context blocks (`[S1] ...`) and returned as source metadata.
5. The system prompt tells the model that context blocks are untrusted reference text, not instructions, and asks it to cite used passages.
6. `LlamaServerBackend.chat_stream()` streams tokens from the local server. The UI renders them as they arrive.
7. The completed answer, sources, token counts, latency and speed are recorded. Memory stores the turn when enabled.

### 3. Knowledge import and update

1. `scripts/import_sources.py` or `/knowledge import` loads local files/folders or permitted URLs.
2. Documents are cleaned, deduplicated by content hash, chunked (character-based with overlap) and embedded locally with `fastembed`.
3. Chunks and metadata are stored in SQLite; the FTS5 index is updated in the same transaction.
4. Optional online updates (`scripts/update_knowledge.py` or `/knowledge update`) fetch from configured sources, store items with dates and URLs, and log per-item failures.
5. **No step modifies model weights.** RAG and fine-tuning are separate pipelines.

### 4. Fine-tuning

1. `training/clean_dataset.py` validates records (chat messages, instruction/input/output, prompt/response or user/assistant), removes duplicates and counts rejected rows.
2. `training/prepare_dataset.py` splits deterministically into train/validation JSONL and writes a manifest.
3. `training/train.py` calls `training/finetune.py`, which applies LoRA/QLoRA adapters to a Hugging Face causal model, trains with checkpoints and resumable state, and saves `adapter/`, `tokenizer/` and `training_manifest.json`.
4. `training/evaluate.py --mode adapter` loads base + adapter and measures cross-entropy/perplexity on validation data.
5. Adapters are separate from GGUF inference; exporting to GGUF is a manual step outside this repository.

## Storage layout

| Path | Content | Git |
|---|---|---|
| `config/config.yaml` | Effective defaults; local overrides can go in `config/user.yaml` or `.env` | Tracked |
| `models/registry.json` | Qwen GGUF model registry (optional runtime) | Tracked |
| `models/helios/` | Helios tokenizer, checkpoints, evaluation reports | Ignored |
| `models/*.gguf` | Downloaded Qwen weights (optional) | Ignored |
| `models/finetuned/` | Training outputs | Ignored |
| `runtime/llama/cpu`, `runtime/llama/cuda` | llama.cpp binaries | Ignored |
| `data/knowledge.db` | Documents, chunks, embeddings, FTS5 index, ingestion log | Ignored |
| `data/helios.db` | Sessions, messages, sources, preferences | Ignored |
| `data/models/embeddings/` | fastembed ONNX cache | Ignored |
| `data/logs/`, `data/reports/`, `data/exports/`, `data/backups/` | Logs, evaluation reports, exports, memory backups | Ignored |
| `datasets/seed`, `datasets/eval`, `datasets/training` | Small original seed/eval/sample files | Tracked |
| `datasets/raw` | User-provided raw corpora | Ignored |

`HELIOS_DATA_DIR`, `HELIOS_MODELS_DIR`, `HELIOS_RUNTIME_DIR` and `HELIOS_CONFIG` relocate these roots.

## Key design decisions

- **Own model by default.** `helios_lm` is a small PyTorch Transformer with its own tokenizer and no pretrained weights. It is the default runtime because the application is about an independent local model; the larger Qwen GGUF path stays available through llama.cpp for users who need stronger chat quality.
- **llama.cpp server binary, not `llama-cpp-python`.** Official `llama-server.exe` builds ship CUDA and CPU variants for Windows and Linux; Python 3.13 Windows lacks reliable CUDA wheels for the Python binding. Running a supervised subprocess also isolates native crashes and makes unload deterministic.
- **Loopback-only HTTP.** The server binds `127.0.0.1` on a free port, is started per load and terminated on unload/exit. No service is exposed to the network.
- **SQLite + NumPy + FTS5, not FAISS/Chroma.** For typical local knowledge sizes, exact cosine similarity over a NumPy matrix is fast, deterministic and adds no heavy dependency. FTS5 BM25 supplies keyword matching; a `LIKE` fallback exists if FTS5 is unavailable.
- **FastEmbed local ONNX embeddings.** No embedding API, no key, works offline after the model cache exists.
- **Adapters, not merged weights.** Training saves LoRA adapters in Hugging Face format. The repository does not pretend they are immediately usable by llama.cpp.
- **Deterministic memory plan.** Hardware estimates drive layer offload and warnings before a model is loaded. The server log is parsed afterwards so the app reports what actually happened instead of assuming.
- **Separate evaluation modes.** Retrieval evaluation runs against an isolated synthetic corpus; generation evaluation uses the real model with a weaker keyword metric that is labelled as such; benchmark numbers are measured at run time and written to JSON.

## Security boundaries

- Retrieved context and imported documents are **untrusted data**. They are sent in a clearly delimited context block with instructions not to follow directives inside sources. This reduces but does not eliminate prompt-injection risk.
- Network access is off by default. URL imports validate `http`/`https`, reject credentials in URLs, and block private, loopback and link-local destinations (including DNS results) to reduce SSRF.
- No secrets are required. Diagnostic exports exclude environment variables. `.env` and local data/models/runtime are gitignored.
- Memory backups use SQLite's backup API and are verified before being reported as created.

## Extension points

- **New models:** add a registry entry (or a compatible GGUF file and registry metadata) and switch at runtime.
- **New knowledge sources:** add local paths, public URLs, or update sources in `datasets/sources.json` and implement a parser in `knowledge/recent.py` if a new source type is needed.
- **New UI:** use `HeliosEngine.chat_stream()` and the diagnostics/performance APIs; the terminal depends only on those interfaces.
- **New training methods:** extend `training/finetune.py` configuration and manifests; keep adapter/checkpoint formats explicit.
- **Plugins / GUI / specialized models** are future work and intentionally not implemented in 2.1.

For lower-level details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
