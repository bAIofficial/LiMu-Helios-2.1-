# LiMu Helios 2.1

**Independent Intelligence. Local Knowledge. Open Development.**

LiMu Helios 2.1 is a local-first AI assistant for Windows and Linux. Its default language model is **Helios**, the project's own decoder-only Transformer, written from scratch in `helios_lm/` and trained on this machine. No pretrained weights are loaded. The app also has a local SQLite knowledge base (RAG), conversation memory, a code assistant and optional Qwen GGUF models through llama.cpp.

**Honest status:** Helios is a **1,721,664-parameter prototype** with **PARTIALLY TRAINED** status. It writes English-like text, but the text is incoherent and not factual. The 1.5B-2B target is **not reached** by a trained model. The large model code is ready, but it needs a GPU with at least 24 GB VRAM and a multi-billion-token corpus. Full report: [docs/HELIOS_FROM_SCRATCH.md](docs/HELIOS_FROM_SCRATCH.md).

```
====================================================
                 LiMu Helios 2.1
            INDEPENDENT LOCAL AI
====================================================

SYSTEM STATUS: INITIALIZING
PROFILE: EFFICIENT - Balanced default. Good quality with moderate memory.
INFERENCE ENGINE: NATIVE HELIOS (PyTorch, trained from scratch)
GPU: DETECTING
KNOWLEDGE DATABASE: CHECKING
MEMORY: INITIALIZING
MODEL: LOADING native Helios from-scratch checkpoint (...)
MODEL: READY (native Helios from scratch on CPU, context 128 tokens) in 0.06 s

SYSTEM STATUS: READY

Helios >
```

## Native Helios model

`helios_lm/` contains the whole stack: model architecture, byte-level BPE tokenizer, data pipeline, trainer, checkpoints and evaluation. It uses only PyTorch and NumPy.

| Preset | Real parameter count | Trained |
|---|---|---|
| `prototype` | 1,721,664 | **Partially trained**: 15,000 pretraining steps on WikiText-2 (4.24M English tokens, 30.72M tokens seen) + 40 SFT steps on 7 sample examples |
| `100m` | 100,685,568 | Not trained |
| `300m` | 299,942,912 | Not trained |
| `500m` | 492,893,440 | Not trained |
| `1b` | 986,291,712 | Not trained |
| `final` | 1,677,854,720 (inside 1.5B-2B) | **Not trained**: needs a >= 24 GB VRAM GPU, a multi-billion-token corpus and days-weeks of compute |

Architecture of the trained prototype: 3 layers, `d_model` 192, 4 heads, grouped-query attention, RMSNorm, RoPE, SwiGLU, tied embeddings, context 128 tokens. Tokenizer: own byte BPE, vocabulary 2,048. Training data: WikiText-2 raw (English, CC BY-SA 3.0 + GFDL), 4,238,399 tokens.

| Measurement (prototype, step 15,000) | Value |
|---|---|
| Pretraining | 15,000 steps, 30,720,000 tokens, CPU, 1,607 s |
| Final train loss | 3.1665 |
| Validation loss / perplexity | 3.5256 / 33.97 (8 batches); full validation ppl 27.14 |
| Held-out test loss / perplexity | 3.3092 / 27.36 |
| Token accuracy | 0.350 (test) |
| SFT | 40 steps on 7 sample examples; validation loss rose to 5.56 (overfit) |

Data, tokenizer and checkpoints are local artifacts under `data/helios/` and `models/helios/` and are not committed to git. The config points to `models/helios/runs/prototype/checkpoints/step-015000`.

## Quick start (Windows)

### Run on this development PC

The trained prototype checkpoint is already in `models/helios/`. Start the app:

```bat
run.bat
```

`run.bat` runs `python main.py`. The default `config/config.yaml` uses `helios.runtime: helios`, so the app loads the native Helios checkpoint. Choose **1 Chat** or **2 Code** in the menu.

The terminal needs `.venv` with `requirements.txt` and PyTorch (included in `requirements-training.txt`). The app fits the long chat prompt into the prototype's 128-token context: when the system prompt and history do not fit, it sends only the last user message and keeps room for the reply.

### Fresh clone or new PC

1. Run `install.bat` (creates `.venv`, installs dependencies, prepares llama.cpp runtime and checks the installation).
2. Install PyTorch for the native runtime: `.venv\Scripts\python.exe -m pip install -r requirements-training.txt`.
3. Get a Helios checkpoint. Either copy `models/helios/` from a trained run, or train the prototype from scratch:

```bat
.venv\Scripts\python.exe -m helios_lm.data fetch --source wikitext2 --data-dir data/helios
.venv\Scripts\python.exe -m helios_lm.data filter --source wikitext2 --data-dir data/helios
.venv\Scripts\python.exe -m helios_lm.tokenizer --corpus data/helios/cleaned/wikitext2/train.jsonl --output models/helios/tokenizer.json --vocab-size 2048 --sample-characters 1500000
.venv\Scripts\python.exe -m helios_lm.data tokenize --source wikitext2 --data-dir data/helios --tokenizer models/helios/tokenizer.json --out data/helios/processed/helios-en-v1 --version helios-en-wikitext2-v1
.venv\Scripts\python.exe -m helios_lm.train --config prototype --data-dir data/helios/processed/helios-en-v1 --tokenizer models/helios/tokenizer.json --run-dir models/helios/runs/prototype --batch-size 16 --seq-len 128 --max-steps 15000 --lr 1e-3 --min-lr 1e-4 --warmup-steps 250 --weight-decay 0.01 --eval-interval 500 --eval-batches 8 --save-interval 500 --log-interval 100 --sample-every 500
```

4. Set `helios.checkpoint` in `config/config.yaml` to the trained checkpoint folder, then run `run.bat`.

The full step-by-step training and evaluation commands are in [docs/HELIOS_FROM_SCRATCH.md](docs/HELIOS_FROM_SCRATCH.md).

### Optional: use Qwen GGUF models (llama.cpp) instead

The older GGUF runtime is still included. It is stronger for chat, but it is no longer the default.

```bat
.venv\Scripts\python.exe scripts\download_model.py
set HELIOS_RUNTIME=llama
run.bat
```

Set `helios.runtime: llama` in `config/config.yaml` to make that choice permanent. Qwen2.5-1.5B-Instruct Q4_K_M (Apache-2.0, ~1.1 GB) and Qwen2.5-0.5B-Instruct Q4_K_M (~0.5 GB) are Apache-2.0 models from [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF); weights are downloaded, checked by SHA-256 and never committed.

### Option: installer EXE

`installer\build_installer.py` builds `dist\LiMu-Helios-2.1-Setup.exe`. It installs the app for the current user, prepares `.venv`, the llama.cpp runtime and the embedding model, and downloads Qwen2.5-1.5B-Instruct as an optional fallback model. It does not train or copy the Helios checkpoint.

## What is verified, and what is not

Checks were run on the development machine: Windows 11, Python 3.13.13, Intel Core i7 (16 logical cores), 16 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM.

| Area | Status | Evidence |
|---|---|---|
| Native Helios runtime (`run.bat`, default config) | Verified | Loads `step-015000` on CPU in 0.06 s, streams a 112-token reply at ~732 tok/s, 128-token context |
| Helios from-scratch model (`helios_lm`) | Partially trained (prototype only) | 1,721,664 parameters trained on CPU for 15,000 steps on 30.72M tokens of WikiText-2; val ppl 33.97, held-out test ppl 27.36; 1.678B `final` architecture verified on the meta device but **not trained** |
| Helios model quality | **Low** | Locally fluent but incoherent text; SFT on 7 examples overfits. Not a replacement for a general chat model |
| Unit tests, lint, format, type checks | Verified | 103 unit tests passed (3 integration tests skipped); Ruff, Ruff format and mypy passed |
| Optional Qwen GGUF runtime (llama.cpp, CUDA) | Verified before the Helios default | 28/29 layers offloaded on RTX 4050, ~906 MB CUDA model buffer, load ~1.6 s, streamed answers |
| Local embeddings, hybrid RAG, citations | Verified | Real `BAAI/bge-small-en-v1.5` embeddings, seeded retrieval, integration test with a grounded reply and `[S1]` source |
| Local memory persistence across restart | Verified | Integration test closes and recreates the engine, then checks the stored turn and sources |
| Retrieval evaluation (6 queries, 6-document synthetic corpus) | Verified | Hit@1 = 1.0, Hit@k = 1.0, MRR = 1.0, citation validity = 1.0 |
| Generation evaluation (Qwen 1.5B) | Verified (partial) | 3 of 14 items scored in the terminal session: keyword coverage 1.000; a rough keyword check, not a standard benchmark |
| Main menu, Low/Efficient/Max profiles, code assistant | Verified on the installed copy | Real session: menu → Code → run → `/menu` → Low → Chat answered; code generated, saved and run |
| Windows installer EXE | Verified (shortcuts not tested) | Full install into a temp folder exited 0 and the installed copy started |
| LoRA pipeline (`training/`) | Partially verified | Real 2-step CPU run with a tiny random test model; **no real Qwen fine-tune was run** |
| CUDA LoRA / QLoRA | **Not verified** | Only a CPU PyTorch build was available here |
| GitHub Actions on github.com | **Not run** | Workflow is written for Windows and Ubuntu, Python 3.11 and 3.13; the same local checks passed on Windows |
| Ubuntu runtime execution | **Not verified on this machine** | Linux code paths exist, but only Windows was executed here |

## Features

- **Native Helios model** — own decoder-only Transformer, own BPE tokenizer, AdamW trainer with resume, SHA-256 checkpoint manifests, held-out evaluation and generation CLI, all in `helios_lm/`.
- **Native runtime** — `core/helios_backend.py` loads a Helios checkpoint with PyTorch and streams tokens through the same interface as llama.cpp. It fits prompts into small contexts and reports real token counts and speed.
- **Real local inference (optional)** — `llama-server.exe` from pinned llama.cpp `b13525`, GGUF Q4_K_M models, streaming tokens, usage-based token counts and speed metrics.
- **Hardware awareness** — detects CPU, RAM and NVIDIA GPUs; estimates weights + KV cache + overhead before loading; offloads layers to CUDA when it fits; falls back to CPU with clear warnings.
- **Model abstraction** — model registry, installer with size/SHA-256 verification, `/model list`, `/model info`, `/model switch`, opt-in backend, GPU layers and context length.
- **Hybrid RAG knowledge engine** — document loading, cleaning, chunking, duplicate detection, local ONNX embeddings (384-dim), SQLite FTS5 BM25 keyword search, hybrid ranking and `[S1]`-style source references.
- **Optional recent-information updates** — off by default; RSS/Atom feeds and Wikipedia API updates with date filtering, logs, duplicate detection and per-item failure recovery. Offline knowledge is never described as current.
- **Local memory** — SQLite conversation sessions, optional persistent preferences, search, export (Markdown/JSON), import, backup and restore.
- **Fine-tuning pipeline** — dataset cleaning, splitting, tokenization, LoRA (QLoRA where supported), checkpoints, resume, adapter evaluation and manifests. It saves adapters, not GGUF files.
- **Terminal interface and menu** — real status checks, main menu with Chat, Code, Status and three performance profiles (Low, Efficient, Max), streaming output, source listing, timing/token footer and 29 slash commands.
- **Code assistant** — the Code menu or `/code <task>` asks the loaded model for a complete program, saves it under `data/code/`, runs Python and JavaScript files after your confirmation, and sends real error output back to the model to repair a failed run (up to 2 repairs).
- **Performance profiles** — Low, Efficient and Max presets change context size, answer length, retrieval depth and history. Choose one in the menu or with `/profile`; the choice is saved for the next start.
- **Developer mode and monitoring** — `/debug`, `/debug export`, live CPU/RAM/GPU/VRAM statistics, model load time, tokens per second, context usage, database size and retrieval latency.
- **Tested and documented** — 103 unit tests, 3 opt-in real integration tests, reusable evaluation datasets, CI workflow, installers and honest documentation.

## Hardware requirements

Target: Windows 10/11, Python 3.11–3.13, NVIDIA RTX 4050 6 GB VRAM, 16 GB RAM, Intel Core i7. Linux is supported by the code and scripts, but was not executed on Linux during this release's verification.

- **Native Helios prototype:** runs on CPU with under 1 GB RAM and no GPU. It is fast (about 700 tokens/s on the development CPU) but low quality.
- **Optional Qwen CUDA path:** works when an NVIDIA GPU and the CUDA runtime are available. On the RTX 4050 laptop GPU, 28 of 29 layers of the 1.5B model were offloaded and the model used about 1.2 GB of VRAM in total during generation.
- **CPU fallback (Qwen):** used automatically when CUDA is unavailable or disabled with `server.backend: cpu`. Expect slower responses; the 0.5B model is the practical CPU choice.
- **Embeddings:** `fastembed` runs the embedding model on CPU.

## Models

| Model | Role | Runtime | Size | License |
|---|---|---|---|---|
| Helios `prototype` (from scratch) | **Default** | PyTorch (`helios_lm`) | 1,721,664 parameters (~7 MB weights) | Apache-2.0 (project code); training data CC BY-SA 3.0 + GFDL |
| Helios `final` (from scratch) | Target, **not trained** | PyTorch (`helios_lm`) | 1,677,854,720 parameters (meta device) | Apache-2.0 (project code) |
| `qwen2.5-1.5b-instruct-q4_k_m` | Optional fallback | llama.cpp | 1,117,320,736 bytes | Apache-2.0 |
| `qwen2.5-0.5b-instruct-q4_k_m` | Optional small fallback | llama.cpp | 491,400,032 bytes | Apache-2.0 |

Helios checkpoints are local artifacts and are not committed. Qwen weights are downloaded by `scripts/download_model.py`; the registry in `models/registry.json` stores exact URLs, SHA-256 hashes, layer counts and memory-plan inputs. Details: [MODEL_CARD.md](MODEL_CARD.md).

## Terminal commands

Type `/help` inside Helios for the built-in reference.

| Command | Purpose |
|---|---|
| `/help` | Command reference |
| `/info`, `/version` | Version, active model, backend, hardware, storage, internet state |
| `/stats` | Live CPU, RAM, GPU utilization/VRAM, load time, speed, context usage, DB sizes, retrieval latency |
| `/model`, `/model list`, `/model switch <id>`, `/model info [id]` | Inspect or switch Qwen GGUF models (llama.cpp runtime) |
| `/sources` | Show sources and previews from the last answer |
| `/knowledge stats`, `/knowledge search <query>`, `/knowledge import <path\|url> [--license ...] [--source-name ...] [--category ...]`, `/knowledge update [source-id]` | Inspect, search, import and optionally update local knowledge |
| `/memory`, `/memory clear [--all]`, `/memory search <query>`, `/memory sessions`, `/memory new [title]`, `/memory switch <id>`, `/memory export [path]`, `/memory import <path>`, `/memory pref ...` | Manage local conversation memory and preferences |
| `/history`, `/clear` | Show the current conversation; clear the terminal screen |
| `/settings` | Read-only view of effective settings |
| `/menu` | Return to the main menu |
| `/profile [low\|efficient\|max]` | Show or switch the performance profile |
| `/code <task> [--lang <language>] [--run]`, `/code list`, `/code run <file>` | Write code, save it in `data/code/`, list saved files or run a Python/JavaScript file |
| `/benchmark` | Two real generations plus a retrieval measurement; writes a JSON report |
| `/evaluate retrieval`, `/evaluate generation [limit]` | Run reproducible local evaluation; writes a JSON report |
| `/debug [on\|off]`, `/debug export [path]` | Developer diagnostics and sanitized report export |
| `/export [path] [--format markdown\|json]` | Export the current conversation |
| `/backup`, `/restore <file>` | Back up or restore the memory database |
| `/exit` | Unload the model and quit |

## Knowledge: what is actually included

The repository ships **4 short original seed notes** (6 chunks after chunking): Python, the Roman Republic, photosynthesis, and retrieval vs fine-tuning. They test ingestion, embeddings, retrieval, citations and evaluation. They are **not** a general knowledge corpus.

- Import your own documents (`.txt`, `.md`, `.markdown`, `.rst`, `.html`, `.htm`, `.json`, `.jsonl`, `.pdf`) with `/knowledge import` or `scripts/import_sources.py`.
- English Wikipedia XML dumps can be imported with `scripts/import_wikipedia.py` (CC BY-SA 4.0; you download the dump yourself). Verified on a synthetic dump only.
- Optional online updates are defined in `datasets/sources.json` (`wikipedia_featured`, `arxiv_ai`). They are disabled until you enable internet access.
- **RAG is not training.** Adding documents never changes model weights.
- See [DATA_SOURCES.md](DATA_SOURCES.md) and [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md).

## Training and evaluation

From-scratch training of Helios uses `helios_lm` (PyTorch + NumPy): `data.py` for data, `tokenizer.py`, `train.py`, `evaluate.py`, `generate.py` and `checkpoint.py`. Data, tokenizer training, resuming, policy and real measurements are documented in [docs/HELIOS_FROM_SCRATCH.md](docs/HELIOS_FROM_SCRATCH.md).

The separate `training/` folder trains LoRA/QLoRA adapters on Hugging Face causal models (for example Qwen). It does not pretrain a model from scratch, and an adapter is not loaded by the Helios runtime or by llama.cpp.

## Evaluation and reports

Evaluation data lives in `datasets/eval/`:

- `retrieval_corpus.jsonl`: 6 original short documents on Python, SQLite FTS5, the Roman Republic, photosynthesis, Ganymede and TCP/IP.
- `retrieval_questions.jsonl`: 6 questions, one expected title each.
- `generation_eval.jsonl`: 14 prompts across history, science, technology, programming, mathematics, logical reasoning, context retention, general knowledge and language, each with reference keywords.

`/evaluate retrieval` builds an isolated test database and measures Hit@1, Hit@k, MRR, citation validity and latency. `/evaluate generation [limit]` asks the loaded model and scores **keyword coverage** (a rough local check, not a standard benchmark). `/benchmark` measures two real generations plus retrieval. Reports are JSON files under `data/reports/`.

Measured results with the optional Qwen2.5-1.5B-Instruct Q4_K_M model on 2026-12-19: GPU load 28/29 layers on CUDA, ~906 MB CUDA model buffer, load ~1.6 s; `/benchmark` `short_explanation` 70 tokens at 75.13 tok/s, `code_generation` 128 tokens at 86.80 tok/s; `/evaluate generation 3` keyword coverage 1.000 on 3 of 14 items. These are single-machine observations, not general performance claims. Helios prototype loss and perplexity values are in the table above; no quality score is claimed for Helios.

## Tests and development checks

```bash
python -m pytest -q                          # 103 unit tests; 3 integration tests skipped
HELIOS_RUN_INTEGRATION=1 python -m pytest -q -m integration   # needs runtime, models, embedding cache
ruff check .
ruff format --check .
mypy
python -m compileall -q core knowledge training terminal monitoring scripts helios_lm main.py
python scripts/verify_installation.py --check-embeddings
```

`scripts/smoke_test.py` runs a real inference smoke test without the terminal UI.

## Project structure

```
LiMu-Helios-2.1/
├── helios_lm/       From-scratch Helios model: config, model, tokenizer, data, train, checkpoint, evaluate, generate
├── core/            Engine, Helios backend, inference, model manager, hardware, memory, configuration, profiles, coding
├── knowledge/       Loader, embeddings, vector store, ranking, retriever, citations, ingestion, sources, recent updates
├── terminal/        Interface, main menu, commands, formatting, streaming
├── installer/       Windows installer source (Installer.cs) and build script
├── monitoring/      System statistics and performance records
├── training/        Dataset preparation, cleaning, tokenization, LoRA/QLoRA fine-tuning, evaluation
├── scripts/         Runtime setup, model download, verification, smoke test, imports and updates
├── tests/           Unit tests and opt-in real integration tests
├── datasets/        Seed notes, evaluation sets, sample SFT data, source definitions (no raw corpora)
├── models/          registry.json and README (Helios checkpoints and GGUF weights stay local)
├── config/          config.yaml
├── database/        README (databases are created at runtime under data/)
├── docs/            Installation, training, knowledge, architecture, GitHub, troubleshooting, HELIOS_FROM_SCRATCH
├── .github/         CI workflow, issue templates, pull request template
└── requirements*.txt, pyproject.toml
```

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design.

## Privacy and security

- Local-first: models, embeddings, conversations, databases and logs stay on this computer.
- No telemetry, no mandatory external API and no API keys.
- The optional llama.cpp server binds to `127.0.0.1` only.
- Internet access is off by default; URL imports validate schemes and block private/loopback addresses.
- Retrieved documents are treated as untrusted text in the system prompt and never override application instructions. Prompt injection through imported documents cannot be eliminated by prompting alone.
- Memory, backups and exports are plain local SQLite/JSON/Markdown files. You control and can delete them.
- The diagnostic export excludes environment variables.

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Documentation

- [From-scratch Helios report](docs/HELIOS_FROM_SCRATCH.md)
- [Installation](docs/INSTALLATION.md)
- [Knowledge and RAG](docs/KNOWLEDGE.md)
- [LoRA training](docs/TRAINING.md)
- [Architecture](ARCHITECTURE.md) and [detailed architecture](docs/ARCHITECTURE.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Publishing on GitHub](docs/GITHUB.md)
- [Model card](MODEL_CARD.md)
- [Data sources](DATA_SOURCES.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md)

## License

The LiMu Helios 2.1 source code, the `helios_lm` model code and original seed/evaluation documents are released under the Apache License 2.0 (`LICENSE`). Training data and third-party models keep their own licenses; see [MODEL_CARD.md](MODEL_CARD.md) and [DATA_SOURCES.md](DATA_SOURCES.md). Key dependencies: PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), llama.cpp (MIT), Qwen2.5 models (Apache-2.0), FastEmbed (Apache-2.0), `BAAI/bge-small-en-v1.5` (MIT), PyTorch/Transformers/PEFT/Datasets (BSD/Apache-2.0 family). Verify licenses at the linked upstream sources before redistribution.
