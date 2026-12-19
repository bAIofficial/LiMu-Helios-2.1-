# Changelog

All notable changes to LiMu Helios are documented here. The project follows semantic versioning (`MAJOR.MINOR.PATCH`).

## [2.1.0] — 2026-12-19

### Added after the first upload

- **Windows installer EXE:** `installer/Installer.cs` and `installer/build_installer.py` build `dist/LiMu-Helios-2.1-Setup.exe`. It extracts the app to `%LOCALAPPDATA%\LiMu-Helios-2.1` (or `--dir`), runs `install.bat`, downloads and verifies the default model, prepares the embedding model and creates Desktop and Start Menu shortcuts. It updates an existing installation without touching models, runtime, databases or conversations.
- **Main menu and performance profiles:** a terminal menu with Chat, Code, Low, Efficient and Max options. Low uses 2048-token context and 512-token answers; Efficient keeps 4096/1024; Max uses 8192/2048. The profile changes context size, answer length, retrieval depth and history, persists in `data/state.json`, and is available at runtime with `/profile` and `/menu`.
- **Code assistant:** the Code menu or `/code <task>` asks the local model for a complete fenced program, saves it in `data/code/`, offers to run Python and JavaScript files, and sends the real error output back to the model to repair failed runs (up to 2 attempts). `/code list` and `/code run <file>` manage saved files.
- New `/menu`, `/profile` and `/code` commands; unit tests for profiles, the menu and the code assistant (`95 passed, 3 skipped`).

### Changed

- The chat system prompt now tells the model to write complete runnable code in one fenced block and points to the Code menu and `/code`.
- `config/config.yaml` has a `profile` setting (default `efficient`); `HELIOS_PROFILE` overrides it.

### Initial release notes

Initial public release of LiMu Helios 2.1.

### Initial features

- **Local inference:** llama.cpp `b13525` server integration (CPU and CUDA runtimes downloaded by `scripts/setup_runtime.py`), GGUF model registry and verified downloader, streaming token output, usage-based token metrics, server-log parsing for offloaded GPU layers and CUDA buffer size, loopback-only binding and clean unload.
- **Hardware planning:** automatic CPU/RAM/NVIDIA detection, memory-plan estimates for weights/KV cache/overhead, automatic CUDA selection with CPU fallback and warnings, configurable context length, GPU layers, backend and threads.
- **Model management:** Qwen2.5-1.5B-Instruct Q4_K_M (default) and Qwen2.5-0.5B-Instruct Q4_K_M (lightweight fallback) registry entries with Apache-2.0 notices, file sizes and SHA-256 verification; `/model list`, `/model info`, runtime `/model switch`.
- **Knowledge engine and RAG:** document loading (text, Markdown, reStructuredText, HTML, JSON/JSONL, PDF), cleaning, chunking, SHA-256 duplicate detection, local ONNX embeddings (`BAAI/bge-small-en-v1.5`, 384-d), SQLite storage with FTS5 BM25 keyword search and exact cosine semantic search, hybrid ranking, source citations, metadata and ingestion log.
- **Knowledge import and optional updates:** `scripts/import_sources.py`, `/knowledge import`, URL import safety checks, Wikipedia XML dump importer, RSS/Atom and MediaWiki update sources in `datasets/sources.json`, `scripts/update_knowledge.py` and `/knowledge update`, date filtering, per-item failure recovery and update logs. Internet off by default.
- **Memory:** SQLite sessions, messages, sources, preferences, search, new/switch session, export to Markdown/JSON, import of JSON exports, online backup with integrity check and confirmed restore; persistent memory can be disabled.
- **Terminal application:** `python main.py`, `run.bat`, real startup checks and banner, streaming responses with timing/token/source footer, `/sources`, and 25 slash commands covering help, info, stats, model, sources, knowledge, memory, history, clear, settings, benchmark, evaluate, debug, export, backup, restore, version and exit.
- **Developer mode and monitoring:** `/debug`, `/debug export` (sanitized diagnostics), live CPU/RAM/GPU/VRAM snapshots, model load time, tokens/s, context usage, DB sizes and retrieval latency.
- **Training pipeline:** dataset cleaning and validation, deterministic train/validation split, tokenization, LoRA fine-tuning with PEFT/Transformers, QLoRA code path for CUDA + bitsandbytes environments, checkpoints, resume, adapter evaluation and training manifests. Adapters are not auto-exported to GGUF.
- **Evaluation:** reproducible retrieval evaluation, real generation keyword-coverage evaluation, measured benchmark mode and adapter evaluation, with timestamped JSON reports.
- **Tests:** 83 unit tests and 3 opt-in real integration tests (GPU load + streaming RAG + citations + memory persistence; CPU fallback + model switch; real embedding search), using temporary data dirs and doubles for unit isolation.
- **Documentation and repository setup:** README, model card, data sources, architecture, installation, training, knowledge, troubleshooting, GitHub publishing guide, contribution/security/code-of-conduct documents, changelog, environment template, `pyproject.toml`, CI workflow (Windows + Ubuntu, Python 3.11 + 3.13), issue templates and pull request template.
- **Windows scripts:** `install.bat`, `run.bat`, `update.bat`, `uninstall.bat`.

### Verified on the development machine (Windows 11, Python 3.13.13, RTX 4050 Laptop 6 GB, 16 GB RAM)

- Real CUDA inference with Qwen2.5-1.5B-Instruct Q4_K_M: 28/29 layers on GPU, ~906 MB CUDA model buffer, load ~1.6 s.
- Real CPU fallback and switch to Qwen2.5-0.5B-Instruct Q4_K_M.
- Grounded streamed reply with `[S1]` citation; `/sources`, generation evaluation (3/14 items, keyword coverage 1.000) and measured `/benchmark` in a real terminal session.
- Retrieval evaluation on the 6-document synthetic corpus: Hit@1 1.0, Hit@k 1.0, MRR 1.0, citation validity 1.0, mean latency 0.0068 s.
- Live `arxiv_ai` update stored 2 real recent abstracts; Wikipedia XML import verified on a synthetic fixture.
- LoRA pipeline smoke test on a tiny random Llama model (2 CPU steps, checkpoint save/resume, adapter evaluation).
- Ruff check, Ruff format check, mypy, byte-compile, installation verifier (0 warnings), 83 unit tests and 3 integration tests passed.

### Known limitations / not verified in 2.1.0

- Fine-tuning a real Qwen model was not run; CUDA fine-tuning and QLoRA were not run (only CPU PyTorch was available here; QLoRA requires Linux/WSL2 + CUDA + bitsandbytes).
- Live Wikipedia API updates returned HTTP 403 from Wikimedia on the development network; the failure is reported cleanly. No full Wikipedia dump was tested.
- GitHub Actions workflow was not executed on github.com from this environment; Ubuntu execution and Python 3.11/3.12 combinations were not run locally.
- Adapter-to-GGUF export is not implemented; adapters are not loaded by the llama.cpp chat engine.
- GUI, plugin system and additional specialized models remain future work.
