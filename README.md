# LiMu Helios 2.1

**Independent Intelligence. Local Knowledge. Open Development.**

LiMu Helios 2.1 is a local-first, modular AI assistant for Windows and Linux. It runs a real GGUF language model with llama.cpp, retrieves grounded context from a local SQLite knowledge base, keeps local conversation memory and includes a separate LoRA/QLoRA fine-tuning and evaluation pipeline.

It is **not** a mockup, a simulated chatbot or a frontend-only demo. Answers come from a real model running on your computer. It is also **not** a frontier model: the default 1.5B model has clear capability limits, and retrieval, memory and fine-tuning each solve a different problem.

```
====================================================
                 LiMu Helios 2.1
            INDEPENDENT LOCAL AI
====================================================

SYSTEM STATUS: INITIALIZING
INFERENCE ENGINE: CHECKING
GPU: DETECTING
KNOWLEDGE DATABASE: CHECKING
MEMORY: INITIALIZING

SYSTEM STATUS: READY

Helios >
```

## From-scratch Helios model

The project now contains its own decoder-only Transformer and BPE tokenizer in `helios_lm/`, written from scratch with randomly initialized weights (no pretrained weights are loaded). See [docs/HELIOS_FROM_SCRATCH.md](docs/HELIOS_FROM_SCRATCH.md) for the full factual report.

| Preset | Real parameter count | Trained |
|---|---|---|
| `prototype` | 1,721,664 | **Partially trained**: 15,000 pretraining steps on WikiText-2 (4.24M English tokens, 30.72M tokens seen) + 40 SFT steps on 7 sample examples |
| `100m` | 100,685,568 | Not trained |
| `300m` | 299,942,912 | Not trained |
| `500m` | 492,893,440 | Not trained |
| `1b` | 986,291,712 | Not trained |
| `final` | 1,677,854,720 (inside 1.5B-2B) | **Not trained**: needs a >= 24 GB VRAM GPU, a multi-billion-token corpus and days-weeks of compute |

Status: **PARTIALLY TRAINED**; the 1.5B-2B target is **not reached** by a trained model. The prototype produces fluent-looking but incoherent English and is not a replacement for the default model. The terminal still defaults to the Qwen GGUF runtime through llama.cpp; set `HELIOS_RUNTIME=helios` (or `helios.runtime: helios` in `config/config.yaml`) to use a native Helios checkpoint. Training data, tokenizer and checkpoints are local artifacts under `data/helios/` and `models/helios/` and are not committed to git.

## What is verified, and what is not

Checks below were run on the development machine: Windows 11, Python 3.13.13, Intel Core i7 (16 logical cores), 16 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM, llama.cpp release `b13525`.

| Area | Status | Evidence |
|---|---|---|
| Real GGUF inference (Qwen2.5-1.5B-Instruct Q4_K_M) | Verified on CUDA | 28/29 layers offloaded, ~906 MB CUDA model buffer, load ~1.6 s, streamed answers |
| Real GGUF inference (Qwen2.5-0.5B-Instruct Q4_K_M) | Verified | Model downloaded with size/SHA-256 check and used by the model-switch integration test |
| CPU-only inference and automatic CPU fallback | Verified | `tests/test_engine.py::test_real_cpu_fallback_and_model_switch` (CPU backend, then switch to the 0.5B model on CUDA) |
| Local embeddings, hybrid RAG, citations | Verified | Real `BAAI/bge-small-en-v1.5` embeddings, seeded retrieval, integration test with a grounded reply and `[S1]` source |
| Local memory persistence across restart | Verified | Integration test closes and recreates the engine, then checks the stored turn and sources |
| Retrieval evaluation (6 queries, 6-document synthetic corpus) | Verified | Hit@1 = 1.0, Hit@k = 1.0, MRR = 1.0, citation validity = 1.0 |
| Real generation evaluation | Verified (partial) | 3 of 14 items scored in the terminal session: keyword coverage 1.000; this is a rough keyword check, not a standard benchmark |
| Benchmark command | Verified | Measured on this machine, see [Measured results](#measured-results-from-the-development-machine) |
| Terminal application (`python main.py`, `run.bat`) | Verified | Startup, streaming chat, `/sources`, `/evaluate`, `/benchmark`, `/stats`, `/exit` checked in a real session |
| Unit tests, lint, format, type checks | Verified | 103 unit tests passed (3 integration tests skipped); Ruff, Ruff format and mypy passed |
| Integration tests | Verified | 3 passed with `HELIOS_RUN_INTEGRATION=1` (run before the profile/code additions) |
| Windows installer EXE | Verified (shortcuts not tested) | Built `dist/LiMu-Helios-2.1-Setup.exe`; a full install into a temp folder (extract, `.venv`, dependencies, llama.cpp runtime, model download, embeddings) exited 0, and the installed copy started. Shortcut creation was not tested (the test used `--no-shortcuts`). |
| Main menu, Low/Efficient/Max profiles | Verified on the installed copy | Real session: menu → Code → run → `/menu` → Low (model reloaded on CUDA in 1.07 s) → Chat answered; the profile is saved for the next start. |
| Code assistant | Verified | Real Qwen2.5-1.5B reply: generated `for i in range(1, 6): print(i)`, saved it in `data/code/`, ran it and printed 1–5 (exit 0, 0.07 s). The repair loop is verified with a scripted backend in unit tests, not yet on a real failed program. |
| LoRA pipeline | Partially verified | Real 2-step CPU run with a tiny random test model, checkpoint save/resume and adapter evaluation; **no real Qwen fine-tune was run** |
| CUDA LoRA / QLoRA | **Not verified** | Only a CPU PyTorch build was available here; QLoRA needs Linux/WSL2 + CUDA + bitsandbytes |
| Live Wikipedia API update | **Failed with HTTP 403 here** | Wikimedia robot policy rejected the Python client from this network; failure is reported cleanly |
| arXiv API update | Verified | Fetched and stored 2 real recent cs.AI abstracts into a separate test data directory |
| Wikipedia XML dump importer | Verified on a synthetic dump | One article stored, talk page skipped; no full dump was downloaded or tested |
| Helios from-scratch model (`helios_lm`) | Partially trained (prototype only) | 1,721,664 parameters trained on CPU for 15,000 steps on 30.72M tokens of WikiText-2; val ppl 33.97, held-out test ppl 27.36; 1.678B `final` architecture verified on the meta device but **not trained** |
| GitHub Actions on github.com | **Not run** | Workflow is written for Windows and Ubuntu, Python 3.11 and 3.13; the same local checks passed on Windows |
| Ubuntu runtime execution | **Not verified on this machine** | Linux code paths exist, but only Windows was executed here |

## Features

- **Real local inference** — `llama-server.exe` from pinned llama.cpp `b13525`, GGUF Q4_K_M models, streaming tokens, usage-based token counts and speed metrics.
- **Hardware awareness** — detects CPU, RAM and NVIDIA GPUs, estimates weights + KV cache + overhead before loading, offloads layers to CUDA when it fits and falls back to CPU with clear warnings.
- **Model abstraction** — model registry, installer with size/SHA-256 verification, `/model list`, `/model info`, `/model switch`, opt-in choice of backend/GPU layers/context length.
- **Hybrid RAG knowledge engine** — document loading, cleaning, chunking, duplicate detection, local ONNX embeddings (384-dim), SQLite FTS5 BM25 keyword search, normalized hybrid ranking and `[S1]`-style source references.
- **Optional recent-information updates** — off by default; RSS/Atom feeds and Wikipedia API updates with date filtering, logs, duplicate detection and per-item failure recovery. Offline knowledge is never described as current.
- **Local memory** — SQLite conversation sessions, optional persistent preferences, search, export (Markdown/JSON), import, backup and restore. Persistent memory can be disabled completely.
- **Fine-tuning pipeline** — dataset cleaning, splitting, tokenization, LoRA (and QLoRA where supported), checkpoints, resume, adapter evaluation and manifests. It saves adapters, not GGUF files.
- **Terminal interface and menu** — real status checks, a main menu with Chat, Code, Status and three performance profiles (Low, Efficient, Max), streaming output, source listing, timing/token footer and 29 slash commands.
- **Code assistant** — the Code menu or `/code <task>` asks the local model for a complete program, saves it under `data/code/`, runs Python and JavaScript files after your confirmation, and sends the real error output back to the model to repair a failed run (up to 2 repairs).
- **Performance profiles** — Low, Efficient and Max presets change context size, answer length, retrieval depth and history. Choose one in the menu or with `/profile`; the choice is saved for the next start.
- **Windows installer EXE** — `installer\build_installer.py` builds `dist\LiMu-Helios-2.1-Setup.exe`, which installs everything for the current user: project files, `.venv`, dependencies, llama.cpp runtime, the verified default model, the embedding model and shortcuts.
- **Developer mode and monitoring** — `/debug`, `/debug export`, live CPU/RAM/GPU/VRAM statistics, model load time, tokens per second, context usage, database size and retrieval latency.
- **Tested and documented** — 83 unit tests, 3 opt-in real integration tests, reusable evaluation datasets, CI workflow, installers and honest documentation.

## Hardware requirements

Target: Windows 10/11, Python 3.11–3.13, NVIDIA RTX 4050 6 GB VRAM, 16 GB RAM, Intel Core i7. Linux is supported by the code and installers/scripts, but was not executed on Linux during this release's verification.

- **CUDA path:** works when an NVIDIA GPU and the CUDA runtime are available. On the RTX 4050 laptop GPU, 28 of 29 layers of the 1.5B model were offloaded and the model used about 1.2 GB of VRAM in total during generation.
- **CPU fallback:** used automatically when CUDA is unavailable or disabled with `server.backend: cpu`. Expect slower responses; the 0.5B model is the practical CPU choice.
- **RAM:** the default 4096-token context with the 1.5B model used roughly 1.5 GB of system RAM in the model plan plus normal application memory. The memory plan is an estimate, not a guarantee.
- **No GPU required for embeddings:** `fastembed` runs the embedding model on CPU.

## Quick start (Windows)

### Option A: installer EXE

Build the installer once (or use the one in `dist\`):

```bat
.venv\Scripts\python.exe installer\build_installer.py
```

Then double-click `dist\LiMu-Helios-2.1-Setup.exe`, or run it from a terminal:

```bat
dist\LiMu-Helios-2.1-Setup.exe
```

The installer extracts the app to `%LOCALAPPDATA%\LiMu-Helios-2.1`, runs `install.bat` (`.venv`, dependencies, llama.cpp runtime), downloads and verifies the default model, prepares the embedding model, and creates Desktop and Start Menu shortcuts. It needs Python 3.11–3.13 and internet access. Options: `--dir <folder>`, `--skip-model`, `--no-shortcuts`, `--no-pause`. See [installer/README.md](installer/README.md).

### Option B: scripts in the project folder

```bat
install.bat
.venv\Scripts\python.exe scripts\download_model.py
run.bat
```

1. `install.bat` detects Python 3.11–3.13, creates `.venv`, installs Python dependencies, downloads the llama.cpp runtime (CPU, plus CUDA when an NVIDIA GPU is found), prepares directories and verifies the installation, including the local embedding model.
2. `scripts\download_model.py` downloads the default model (Qwen2.5-1.5B-Instruct Q4_K_M, about 1.1 GB) from Hugging Face and checks its size and SHA-256. Model weights are not included in this repository.
3. `run.bat` starts `python main.py` and shows the main menu: **Chat**, **Code**, **Low**, **Efficient**, **Max**, **Status** or **Exit**.

You can also start directly with:

```bat
.venv\Scripts\python.exe main.py
```

### Manual installation (Windows, Linux or macOS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/setup_runtime.py
python scripts/verify_installation.py --check-embeddings
python scripts/download_model.py
python main.py
```

Optional fine-tuning dependencies: `pip install -r requirements-training.txt`. See [docs/TRAINING.md](docs/TRAINING.md) before installing GPU PyTorch.

### Offline use

After the runtime, model and embedding model have been downloaded once, Helios works offline. Internet access is disabled by default (`internet.enabled: false`); only `/knowledge update`, URL imports and scripts that you run explicitly use the network.

## Models

| Id | Base model | Quantization | Size | License | Source |
|---|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` (default) | Qwen2.5-1.5B-Instruct | Q4_K_M GGUF | 1,117,320,736 bytes | Apache-2.0 | [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) |
| `qwen2.5-0.5b-instruct-q4_k_m` (fallback) | Qwen2.5-0.5B-Instruct | Q4_K_M GGUF | 491,400,032 bytes | Apache-2.0 | [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) |

Both have a native context of 32,768 tokens; Helios defaults to 4,096 tokens to stay within 6 GB VRAM and 16 GB RAM. The registry in `models/registry.json` stores exact download URLs, SHA-256 hashes, layer counts and approximate memory-plan inputs. Details and limitations are in [MODEL_CARD.md](MODEL_CARD.md).

```bat
.venv\Scripts\python.exe scripts\download_model.py --list
.venv\Scripts\python.exe scripts\download_model.py --model-id qwen2.5-0.5b-instruct-q4_k_m
```

## Terminal commands

Type `/help` inside Helios for the built-in reference.

| Command | Purpose |
|---|---|
| `/help` | Command reference |
| `/info`, `/version` | Version, active model, backend, hardware, storage, internet state |
| `/stats` | Live CPU, RAM, GPU utilization/VRAM, load time, speed, context usage, DB sizes, retrieval latency |
| `/model`, `/model list`, `/model switch <id>`, `/model info [id]` | Inspect or switch models |
| `/sources` | Show sources and previews from the last answer |
| `/knowledge stats`, `/knowledge search <query>`, `/knowledge import <path\|url> [--license ...] [--source-name ...] [--category ...]`, `/knowledge update [source-id]` | Inspect, search, import and optionally update local knowledge |
| `/memory`, `/memory clear [--all]`, `/memory search <query>`, `/memory sessions`, `/memory new [title]`, `/memory switch <id>`, `/memory export [path]`, `/memory import <path>`, `/memory pref ...` | Manage local conversation memory and preferences |
| `/history`, `/clear` | Show the current conversation; clear the terminal screen |
| `/settings` | Read-only view of effective settings |
| `/menu` | Return to the main menu |
| `/profile [low\|efficient\|max]` | Show or switch the performance profile; reloads the model when loaded |
| `/code <task> [--lang <language>] [--run]`, `/code list`, `/code run <file>` | Write code, save it in `data/code/`, list saved files or run a Python/JavaScript file |
| `/benchmark` | Two real generations plus a retrieval measurement; writes a JSON report |
| `/evaluate retrieval`, `/evaluate generation [limit]` | Run reproducible local evaluation; writes a JSON report |
| `/debug [on\|off]`, `/debug export [path]` | Developer diagnostics and sanitized report export |
| `/export [path] [--format markdown\|json]` | Export the current conversation |
| `/backup`, `/restore <file>` | Back up or restore the memory database |
| `/exit` | Unload the model and quit |

Example:

```
Helios > What gases do plants absorb and release during photosynthesis?
Helios: Plants absorb carbon dioxide (CO2) and water (H2O) during photosynthesis and release oxygen (O2)... [S1]
[Helios: 76 completion tokens (usage) | 55.7 tok/s | 1.36 s | retrieval 0.01 s | 5 local source(s)]

Sources:
[S1] Photosynthesis: a short seed note | LiMu Helios seed notes | local document (no URL) | License: CC0-1.0 | score 1.000
...
```

## Knowledge: what is actually included

The repository ships **4 short original seed notes** (6 chunks after chunking): Python, the Roman Republic, photosynthesis, and retrieval vs fine-tuning. They exist to test ingestion, embeddings, retrieval, citations and evaluation. They are **not** a general knowledge corpus.

- For broader knowledge, import your own documents (`.txt`, `.md`, `.markdown`, `.rst`, `.html`, `.htm`, `.json`, `.jsonl`, `.pdf`) with `/knowledge import` or `scripts/import_sources.py`.
- English Wikipedia XML dumps can be imported with `scripts/import_wikipedia.py` (CC BY-SA 4.0; you download the dump yourself). The importer was verified on a synthetic dump, not a full Wikipedia download.
- Optional online updates are defined in `datasets/sources.json` (`wikipedia_featured`, `arxiv_ai`). They are disabled until you enable internet access.
- **RAG is not training.** Adding documents never changes model weights.
- See [DATA_SOURCES.md](DATA_SOURCES.md) and [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md).

## Fine-tuning: separate, optional and honest

`training/` trains a LoRA (or QLoRA where supported) adapter on a causal language model. It does **not** pretrain a model from scratch, and the adapter is not automatically loaded by the llama.cpp chat engine or exported to GGUF.

What was verified here: a real 2-step CPU LoRA run on `hf-internal-testing/tiny-random-LlamaForCausalLM` (adapter saved, loss recorded, resume worked, adapter evaluation ran). That is a pipeline smoke test with a random toy model, not a useful model. A real fine-tune of Qwen2.5-0.5B-Instruct and any CUDA/QLoRA training were **not** run on this machine.

```bash
python training/train.py --base-model Qwen/Qwen2.5-0.5B-Instruct --output-dir models/finetuned/helios-sft-v1 --max-steps 5
python training/evaluate.py --mode adapter --base-model Qwen/Qwen2.5-0.5B-Instruct --adapter models/finetuned/helios-sft-v1/adapter
```

Read [docs/TRAINING.md](docs/TRAINING.md) for data formats, hardware guidance, checkpoints, resume, evaluation and the manual adapter export path.

## Evaluation and reports

Evaluation data lives in `datasets/eval/`:

- `retrieval_corpus.jsonl`: 6 original short documents on Python, SQLite FTS5, the Roman Republic, photosynthesis, Ganymede and TCP/IP.
- `retrieval_questions.jsonl`: 6 questions, one expected title each.
- `generation_eval.jsonl`: 14 prompts across history, science, technology, programming, mathematics, logical reasoning, context retention, general knowledge and language, each with reference keywords.

`/evaluate retrieval` builds an isolated test database from the retrieval corpus and measures Hit@1, Hit@k, MRR, citation validity and latency. `/evaluate generation [limit]` asks the real model and scores **keyword coverage** (a rough local check, not a standard benchmark). `/benchmark` measures two real generations (short explanation and code generation) plus retrieval. Reports are JSON files under `data/reports/`. Compare models only under the same conditions.

### Measured results from the development machine

These are single-machine observations from 2026-12-19, not general performance claims:

- GPU load: 28/29 layers on CUDA, ~906 MB CUDA model buffer, total GPU VRAM during generation about 1202 MB of 6141 MB, load 1.59–1.62 s.
- Terminal session with Qwen2.5-1.5B-Instruct Q4_K_M: 76 completion tokens at 55.7 tok/s for the grounded photosynthesis answer.
- `/benchmark` (max 128 new tokens, real generations): `short_explanation` 70 tokens in 0.93 s (75.13 tok/s, first token 0.26 s); `code_generation` 128 tokens in 1.47 s (86.80 tok/s, first token 0.26 s); retrieval 0.006 s.
- `/evaluate generation 3`: keyword coverage 1.000 on 3 of 14 items (history 2, science 1); mean speed 71.14 tok/s. The other 11 items were not scored.
- Retrieval evaluation on the 6-document synthetic corpus: Hit@1 1.0, Hit@k 1.0, MRR 1.0, citation validity 1.0, mean latency 0.0068 s.
- Online update: `arxiv_ai` fetched and stored 2 real recent abstracts in a separate test data directory; live `wikipedia_featured` failed with HTTP 403 from Wikimedia on this network.

## Tests and development checks

```bash
python -m pytest -q                          # 95 unit tests; 3 integration tests skipped
HELIOS_RUN_INTEGRATION=1 python -m pytest -q -m integration   # needs runtime, models, embedding cache
ruff check .
ruff format --check .
mypy
python -m compileall -q core knowledge training terminal monitoring scripts main.py
python scripts/verify_installation.py --require-model --check-embeddings
```

`scripts/smoke_test.py` runs a real inference smoke test without the terminal UI.

## Project structure

```
LiMu-Helios-2.1/
├── main.py, run.bat, install.bat, update.bat, uninstall.bat
├── core/            Engine, inference, model manager, hardware, memory, configuration, logging, downloads, profiles, coding
├── knowledge/       Loader, embeddings, vector store, ranking, retriever, citations, ingestion, sources, recent updates
├── terminal/        Interface, main menu, commands, formatting, streaming
├── installer/       Windows installer source (Installer.cs) and build script
├── monitoring/      System statistics and performance records
├── training/        Dataset preparation, cleaning, tokenization, LoRA/QLoRA fine-tuning, evaluation
├── scripts/         Runtime setup, model download, verification, smoke test, imports and updates
├── tests/           Unit tests and opt-in real integration tests
├── datasets/        Seed notes, evaluation sets, sample SFT data, source definitions (no raw corpora)
├── models/          registry.json and README (weights are downloaded, never committed)
├── config/          config.yaml
├── database/        README (databases are created at runtime under data/)
├── docs/            Installation, training, knowledge, architecture, GitHub, troubleshooting
├── .github/         CI workflow, issue templates, pull request template
└── requirements*.txt, pyproject.toml
```

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design.

## Privacy and security

- Local-first: models, embeddings, conversations, databases and logs stay on this computer.
- No telemetry, no mandatory external API and no API keys.
- The inference server binds to `127.0.0.1` only.
- Internet access is off by default; URL imports validate schemes and block private/loopback addresses.
- Retrieved documents are treated as untrusted text in the system prompt and never override application instructions. As with any LLM, prompt-injection cannot be eliminated by prompting alone; review sources you import.
- Memory, backups and exports are plain local SQLite/JSON/Markdown files. You control and can delete them.
- The diagnostic export excludes environment variables.

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Training](docs/TRAINING.md)
- [Knowledge and RAG](docs/KNOWLEDGE.md)
- [Architecture](ARCHITECTURE.md) and [detailed architecture](docs/ARCHITECTURE.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Publishing on GitHub](docs/GITHUB.md)
- [Model card](MODEL_CARD.md)
- [Data sources](DATA_SOURCES.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md)

## License

The LiMu Helios 2.1 source code and original seed/evaluation documents are released under the Apache License 2.0 (`LICENSE`). Model weights and third-party datasets keep their own licenses; see [MODEL_CARD.md](MODEL_CARD.md) and [DATA_SOURCES.md](DATA_SOURCES.md). Key dependencies: llama.cpp (MIT), Qwen2.5 models (Apache-2.0), FastEmbed (Apache-2.0), `BAAI/bge-small-en-v1.5` (MIT), PyTorch/Transformers/PEFT/Datasets (BSD/Apache-2.0 family). Verify licenses at the linked upstream sources before redistribution.
