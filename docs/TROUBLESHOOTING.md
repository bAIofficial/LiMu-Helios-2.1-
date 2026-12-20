# Troubleshooting

Run `python scripts/verify_installation.py --require-model --check-embeddings` first; it checks most failure points and prints what is missing. With the default native Helios runtime it checks PyTorch, the Helios checkpoint and the tokenizer; with `helios.runtime: llama` it checks the llama.cpp binaries and Qwen model. Logs are in `data/logs/helios.log` (and `data/logs/llama-server.log` for Qwen).

## Installation and Python

**`install.bat` says no compatible Python was found**
Install 64-bit Python 3.11, 3.12 or 3.13 from https://www.python.org/downloads/ and enable "Add python.exe to PATH". Verify with `py -3 --version` or `python --version`.

**`Virtual environment not found. Run install.bat first.`**
Run `install.bat`, or create the venv manually (see [INSTALLATION.md](INSTALLATION.md)). `run.bat` expects `.venv\Scripts\python.exe`.

**`python` opens the Microsoft Store**
That is the Windows alias stub. Install Python from python.org, or disable the alias under Settings → Apps → Advanced app settings → App execution aliases.

**pip dependency installation fails**
Check internet, proxy and disk space. Use a recent pip (`python -m pip install --upgrade pip`). On company networks, configure `HTTPS_PROXY`. Errors are not ignored by `install.bat`; read the pip message. `fastembed` installs `onnxruntime`, which needs a supported 64-bit Python.

**`pip install torch` is huge or installs CPU-only**
Training dependencies are optional. For CUDA PyTorch, install the matching wheel from https://pytorch.org/get-started/locally/ first, then `pip install -r requirements-training.txt` (pip keeps the installed CUDA torch if the version matches; otherwise install training packages without overwriting torch).

## Runtime binaries

**`Runtime binaries are also missing: python scripts/setup_runtime.py`**
Run `python scripts/setup_runtime.py`. Check `runtime/llama/cpu/llama-server.exe` (Windows) or `runtime/llama/cpu/llama-server` (Linux). Use `--variant cpu` for CPU only, `--force` to reinstall. If the download fails, check GitHub access and disk space.

**`llama.cpp CUDA runtime` missing but GPU exists**
`setup_runtime.py` downloads CUDA assets when it detects an NVIDIA GPU. Check `nvidia-smi` works. If the CUDA assets fail to extract or start, Helios falls back to CPU (watch for the warning in the startup output and logs).

## Native Helios runtime (default)

The default `config/config.yaml` uses `helios.runtime: helios`, so the app loads the trained native Helios checkpoint, not Qwen.

**`Helios checkpoint not found: ...`**
The checkpoint is a local artifact and is not in the repository. Train the prototype (see [HELIOS_FROM_SCRATCH.md](HELIOS_FROM_SCRATCH.md)) or copy `models/helios/` from a trained run. Check that `helios.checkpoint` in `config/config.yaml` points to the checkpoint folder (default `models/helios/runs/prototype/checkpoints/step-015000`).

**`The native Helios runtime needs PyTorch`**
Install the training dependencies once: `.venv\Scripts\python.exe -m pip install -r requirements-training.txt`.

**Helios answers are nonsense or stop early**
The prototype has 1,721,664 parameters and a 128-token context. Its text is locally fluent but incoherent; this is a model limit, not a bug. When the system prompt and history do not fit, the backend sends only the last user message and keeps about half of the context for the reply. To get useful chat answers, use the optional Qwen runtime: `set HELIOS_RUNTIME=llama` and install a Qwen GGUF model.

**`/model list` or `/model switch` does not change the active model**
Those commands control the Qwen GGUF registry, which is used only when `helios.runtime: llama`. With the native runtime, change `helios.checkpoint` and restart.

## Qwen GGUF model loading (llama.cpp runtime)

Use these only when `helios.runtime` is `llama` (or `HELIOS_RUNTIME=llama`).

**`Model file not found` / `MODEL: NOT LOADED`**
Download it:

```bat
.venv\Scripts\python.exe scripts\download_model.py
.venv\Scripts\python.exe scripts\download_model.py --list
.venv\Scripts\python.exe scripts\download_model.py --verify
```

If a download was interrupted, run the command again or use `--force`. The downloader checks byte size and SHA-256. The active model id must exist in `models/registry.json` and be installed in `models/`.

**`The active model id is not in the registry`**
Your config `model.active` (or saved `data/model_state.json`) names an unknown id. Run `/model list` in Helios or edit `config/config.yaml`. If a switch failed after unloading, `/model switch <previous-id>` reloads the previous model.

**CUDA requested but CPU is used**
Possible causes: no NVIDIA GPU detected, CUDA runtime missing, driver problem, or the memory plan decided that the model does not fit and fell back to CPU. Check `/info`, `/model info` and `data/logs/llama-server.log`. You can force CPU with `server.backend: cpu` and `model.gpu_layers: 0`; force GPU layers with `model.gpu_layers: 20` if auto offload fails.

**CUDA out-of-memory / server exits during load**
Reduce `model.context_length` (for example 2048), reduce `model.gpu_layers` (for example 20) or use `qwen2.5-0.5b-instruct-q4_k_m`. Close GPU-heavy apps (browsers with hardware acceleration, games). The memory plan is an estimate; driver and other applications share VRAM.

**Very slow generation**
CPU inference is much slower than CUDA; use the 0.5B model. Check `/stats` for actual tokens/s and CPU/RAM. Lower `generation.max_tokens` or `model.context_length`. Antivirus scanning model files can slow the first load.

**Port 8090 in use**
Helios picks a free loopback port automatically and persists the chosen port in the loaded backend. If another process conflicts, change `server.port` in `config/config.yaml` or set `HELIOS_PORT`; the server always binds `127.0.0.1`.

## Model output

**Replies ignore my documents**
Check `/knowledge stats` shows documents/chunks. Run `/knowledge search your question` to see retrieval. Ensure `retrieval.enabled: true` and the question shares vocabulary or meaning with a document. Small models sometimes ignore context; increase `retrieval.top_k` or lower `min_score` carefully. Check `/sources` — if no sources were attached, retrieval returned nothing.

**Answers are wrong or hallucinated**
Small 1.5B/0.5B models hallucinate. Prefer RAG for facts, verify sources with `/sources`, lower `generation.temperature` (for example 0.2) for more deterministic factual answers, and use a larger model only if your hardware fits it. Helios never adds fake citations; a missing source list means the answer came from model weights/history.

**Retrieved context seems long / context usage high**
Check `/stats` for context usage. Reduce `retrieval.top_k`, `retrieval.max_context_chars`, `memory.max_history_messages` or `model.context_length` must be large enough for system prompt + context + history + answer.

**Warnings about `HF_HUB_DISABLE_PROGRESS_BARS`**
Older local config may set this variable; Helios 2.1 no longer sets it, so the warning should not appear. If you set it yourself, remove it from your environment or `.env`.

## Knowledge import and updates

**`Unsupported file type`**
Supported suffixes: `.txt`, `.md`, `.markdown`, `.rst`, `.html`, `.htm`, `.json`, `.jsonl`, `.pdf`. Convert other formats first.

**PDF imported with almost no text**
Scanned/image PDFs need OCR, which is not included. Use a text-based PDF or convert it with an OCR tool first.

**`Internet access is disabled`**
Enable explicitly: set `internet.enabled: true` in `config/config.yaml` or `HELIOS_INTERNET_ENABLED=true` for the session. Internet is off by default. `curl`-style URL imports and `/knowledge update` need this.

**`Please respect our robot policy` / HTTP 403 from Wikipedia**
Observed on the development network for the MediaWiki API. Do not attempt to bypass Wikimedia's policy. Use `scripts/import_wikipedia.py` with an official XML dump, or wait/retry only if your environment permits. The failure is logged and reported; other sources are unaffected when run individually.

**arXiv update fails**
Check internet/proxy and try `python scripts/update_knowledge.py --source arxiv_ai --limit 1`. arXiv may rate-limit; retry later. Errors are logged in the ingestion log and on stderr.

**Embedding model download fails**
`fastembed` downloads `BAAI/bge-small-en-v1.5` on first use into `data/models/embeddings/`. Check access to huggingface.co; set `HF_ENDPOINT` for a mirror if your organization uses one. To re-download, delete that cache folder. The app still starts without embeddings, but retrieval reports it is unavailable.

**`The database is empty`**
Import the seed notes: `python scripts/import_sources.py --source-id helios_seed`, or `/knowledge import datasets/seed`.

## Memory, export and backup

**`Persistent memory is disabled`**
`memory.enabled` is false. Set it to true and restart; without it, history exists only in the current process.

**`/restore` says file not found**
Pass an absolute path or a file name from `data/backups/`. Use `/backup` to create one, or `/restore` without arguments to restore the latest backup. Restore asks for confirmation (`RESTORE`).

**Import conversation fails**
Only JSON exports created by `/export ... --format json` or `/memory export ... --format json` are supported (must contain a `messages` list with `user`/`assistant` roles). Markdown exports are for reading, not import.

## Training

**`Training dependencies are missing`**
`pip install -r requirements-training.txt`. This is optional; base Helios does not need it.

**`QLoRA needs an NVIDIA CUDA GPU` or `QLoRA needs bitsandbytes`**
Expected on systems without CUDA/bitsandbytes. QLoRA is supported only on Linux/WSL2 + CUDA + bitsandbytes in this release and was not verified on Windows here. Use `--method lora` with the 0.5B model, or run under WSL2/Linux with a CUDA PyTorch build and bitsandbytes.

**Training is extremely slow**
You are likely on CPU. Use `--max-steps` small values and a tiny model for pipeline tests. For real fine-tuning use a CUDA GPU; QLoRA is the memory-efficient option on 6 GB VRAM (Linux/WSL2).

**No `checkpoint-N` folder appeared**
With the tiny sample there is only one optimizer step (7 records, batch 1 × accumulation 8). Checkpoints are written at `save_steps` (default 25). Use `--save-steps 1` or more data. The final `adapter/` is saved regardless.

**Adapter does not change terminal answers**
Expected: the terminal runs GGUF models; adapters are Hugging Face PEFT files. Export to GGUF is a manual step not implemented here. See [TRAINING.md](TRAINING.md).

**Adapter evaluation fails to load**
Provide both the same `--base-model` used for training and the `--adapter` directory (the one containing `adapter_config.json`). Ensure validation data is valid JSONL.

## Tests and diagnostics

**Tests show `3 skipped`**
Integration tests require `HELIOS_RUN_INTEGRATION=1` plus installed runtime, models and the embedding cache under `data/models/embeddings/`. This is intentional; they are real-asset tests.

**Tests fail on a missing embedding cache**
Run `python scripts/import_sources.py --source-id helios_seed` once (or `/knowledge import datasets/seed`) with default `HELIOS_DATA_DIR` to populate `data/models/embeddings/`, or unset `HELIOS_DATA_DIR` for `pytest`.

**Collecting diagnostics for a bug report**
Use `/debug export diag.json` or `/debug export` (writes to `data/reports/`). It contains configuration, hardware/plan, backend info, database stats and retrieval summary, and excludes environment variables and secrets. Attach relevant non-private lines from `data/logs/helios.log` and `data/logs/llama-server.log`.

**Terminal colors look wrong / output is garbled**
Set `ui.color: false` in config, or use Windows Terminal. Unicode output requires a UTF-8 capable terminal. Piped output may show progress lines from downloads; set `HF_HUB_DISABLE_PROGRESS_BARS=1` only for non-interactive runs if you do not mind the hub warning.

## Cleanup and reset

Stop Helios first (`/exit`), then:

- Full application data reset: delete `data/` (knowledge, memory, embeddings cache, logs, reports, exports, backups).
- Knowledge only: delete `data/knowledge.db*`.
- Memory only: delete `data/helios.db*` (or use `/memory clear --all`).
- Model reset: delete the `.gguf` file under `models/` and download again.
- Runtime reset: delete `runtime/` and run `python scripts/setup_runtime.py`.
