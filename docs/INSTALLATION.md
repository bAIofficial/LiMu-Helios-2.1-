# Installation Guide

LiMu Helios 2.1 targets Windows 10/11 with Python 3.11–3.13, 16 GB RAM and an NVIDIA RTX 4050 6 GB (or better). It also runs on CPU-only systems. Linux uses the same Python code and scripts; Linux execution was **not** verified on the development machine for this release.

The default language model is the native Helios from-scratch Transformer (`helios_lm`, PyTorch). It needs PyTorch (`requirements-training.txt`) and a local Helios checkpoint under `models/helios/`. Checkpoints are not in git. The optional Qwen GGUF runtime (llama.cpp) is used only when `helios.runtime: llama`.

## Requirements

- Python 3.11, 3.12 or 3.13 (64-bit) with `venv` and `pip`.
- Windows 10/11, or a POSIX shell on Linux.
- Internet access for the first installation (dependencies, PyTorch, embedding model, optional llama.cpp binaries and Qwen model).
- Optional NVIDIA GPU with a recent driver for CUDA inference. No CUDA Toolkit installation is required: `scripts/setup_runtime.py` downloads the CUDA llama.cpp build including its runtime DLLs.
- Disk space: roughly 4–6 GB for the runtime, default model, optional fallback model, dependencies and data.

## Windows: installer EXE

`dist\LiMu-Helios-2.1-Setup.exe` (built with `.venv\Scripts\python.exe installer\build_installer.py`) installs everything for the current user:

1. Extracts the project files to `%LOCALAPPDATA%\LiMu-Helios-2.1` (or `--dir <folder>`).
2. Runs `install.bat`: `.venv`, Python dependencies, llama.cpp runtime (CPU, plus CUDA when an NVIDIA GPU is present) and verification.
3. Downloads the optional Qwen2.5-1.5B-Instruct Q4_K_M model (about 1.1 GB) and verifies its size and SHA-256.
4. Runs `verify_installation.py --require-model --check-embeddings` to prepare the local embedding model.
5. Creates a "LiMu Helios 2.1" shortcut on the Desktop and in the Start Menu.

Run it by double-clicking it, or from a terminal:

```bat
dist\LiMu-Helios-2.1-Setup.exe
dist\LiMu-Helios-2.1-Setup.exe --dir D:\LiMu-Helios-2.1
dist\LiMu-Helios-2.1-Setup.exe --skip-model --no-shortcuts --no-pause
```

The installer needs Python 3.11–3.13 and internet access. Running it again over an existing installation updates the project files and keeps `models`, `runtime`, `data` and `.venv`. See [../installer/README.md](../installer/README.md).

## Windows: `install.bat`

Run `install.bat` from the project folder. It performs these real steps and stops with an error message if any fails:

1. Detects `py -3` or `python` and verifies the version is 3.11–3.13.
2. Creates `.venv` if it does not exist.
3. Upgrades pip and installs `requirements.txt`.
4. Runs `scripts/setup_runtime.py`: downloads pinned llama.cpp `b13525` CPU binaries and, when an NVIDIA GPU is detected, CUDA binaries into `runtime/llama/`.
5. Creates `data`, `models` and `runtime` directories and runs `scripts/verify_installation.py --check-embeddings --skip-model`. This initializes the SQLite databases and downloads/caches the local embedding model (`BAAI/bge-small-en-v1.5`, 384 dimensions).
6. Prints model installation instructions; it does not download the 1.1 GB Qwen model silently.

Then install PyTorch for the native Helios runtime and start:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
run.bat
```

`run.bat` uses the default `helios.runtime: helios` and loads the checkpoint set in `helios.checkpoint`. If `models/helios/` does not exist yet, train the prototype (see [HELIOS_FROM_SCRATCH.md](HELIOS_FROM_SCRATCH.md)) or copy a trained `models/helios/` folder from another machine.

Optional Qwen GGUF runtime (llama.cpp):

```bat
.venv\Scripts\python.exe scripts\download_model.py
set HELIOS_RUNTIME=llama
run.bat
```

To use the smaller 0.5B model instead:

```bat
.venv\Scripts\python.exe scripts\download_model.py --model-id qwen2.5-0.5b-instruct-q4_k_m
```

Set `helios.runtime: llama` in `config/config.yaml` to keep the Qwen runtime, then use `/model switch qwen2.5-0.5b-instruct-q4_k_m` or edit `model.active`.

## Manual installation

### Windows (cmd or PowerShell)

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.venv\Scripts\python.exe scripts\verify_installation.py --check-embeddings
.venv\Scripts\python.exe main.py
```

`scripts/setup_runtime.py` and `scripts/download_model.py` are needed only for the optional Qwen runtime.

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-training.txt
python scripts/verify_installation.py --check-embeddings
python main.py
```

`setup_runtime.py --variant cpu` installs only CPU binaries. `--variant all` installs both. `--force` reinstalls. `scripts/download_model.py --list` shows registered models and whether they are installed; `--verify` checks local files without downloading.

## Verifying the installation

```bat
.venv\Scripts\python.exe scripts\verify_installation.py --require-model --check-embeddings
.venv\Scripts\python.exe scripts\smoke_test.py
```

- `verify_installation.py` checks Python, dependencies, configuration, hardware, runtime binaries, model presence and memory plan, database initialization, embedding readiness and optional training packages. It exits non-zero on failure and prints warnings for missing optional parts.
- `smoke_test.py` starts the real local server, streams a short reply and prints backend, layer offload, model buffer, prompt/completion tokens and speed. It uses the same engine as the app.

Verified example from the development machine (Windows 11, Python 3.13.13, RTX 4050 Laptop 6 GB):

```
[ OK ] llama.cpp CPU runtime: ...\runtime\llama\cpu\llama-server.exe
[ OK ] llama.cpp CUDA runtime: ...\runtime\llama\cuda\llama-server.exe
[ OK ] Active model installed: qwen2.5-1.5b-instruct-q4_k_m (1.04 GB)
[ OK ] Model memory plan: backend=cuda, GPU layers=28/28, estimated RAM 512 MB, VRAM 1578 MB
[ OK ] Knowledge database initialized: 4 documents, 6 chunks, FTS5=on
[ OK ] Memory database initialized
[ OK ] Embedding model ready: BAAI/bge-small-en-v1.5 (dimension 384)
[ OK ] Optional training packages are installed (torch, transformers, peft, datasets, accelerate)
Verification passed with 0 warning(s).
```

The memory-plan estimate (1578 MB VRAM) is conservative; the server actually reported a 906 MB CUDA model buffer and the GPU used about 1.2 GB during generation.

## Optional: fine-tuning dependencies

```bat
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
```

`requirements-training.txt` installs PyTorch from PyPI, which is the **CPU** build on Windows. For CUDA training, install a CUDA PyTorch build first, for example:

```bat
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Check https://pytorch.org/get-started/locally/ for the current index URL matching your driver. QLoRA additionally needs `bitsandbytes` and is supported on Linux/WSL2 with CUDA; no Windows wheel was used or verified here. See [TRAINING.md](TRAINING.md).

## Configuration

- Main config: `config/config.yaml`.
- Performance profile: `profile: low | efficient | max` in `config/config.yaml`, or choose it in the main menu or with `/profile`. A profile sets context length, answer length, retrieval depth and history; the last choice is saved in `data/state.json`. `HELIOS_PROFILE` overrides the file at startup.
- Local overrides: copy to `config/user.yaml` and set `HELIOS_CONFIG=config/user.yaml`, set environment variables, or use `.env` (see `.env.example`). `.env` is gitignored.
- Environment variables: `HELIOS_CONFIG`, `HELIOS_DATA_DIR`, `HELIOS_MODELS_DIR`, `HELIOS_RUNTIME_DIR`, `HELIOS_RUNTIME` (`helios|llama`), `HELIOS_PORT`, `HELIOS_THREADS`, `HELIOS_INTERNET_ENABLED`, `HELIOS_LOG_LEVEL`.
- Helios settings: `helios.runtime` (default `helios`; use `llama` for Qwen GGUF), `helios.checkpoint` (default `models/helios/runs/prototype/checkpoints/step-015000`), `helios.tokenizer` (default `models/helios/tokenizer.json`), `helios.device` (`auto|cpu|cuda`).
- Qwen settings (only with `helios.runtime: llama`): `model.active`, `model.context_length` (default 4096), `model.gpu_layers` (`auto` or a number; 0 = CPU), `server.backend` (`auto|cuda|cpu`).
- Other settings: `retrieval.top_k`, `memory.enabled`, `internet.enabled` (default `false`), `ui.stream`, `ui.show_sources`.

## First run expectations

The banner is followed by real checks, not a scripted animation. With the default native Helios runtime you will see the detected GPU, CPU/RAM, knowledge/memory database counts, a model loading line, and then something like:

```
INFERENCE ENGINE: NATIVE HELIOS (PyTorch, trained from scratch)
MODEL: LOADING native Helios from-scratch checkpoint (models/helios/runs/prototype/checkpoints/step-015000)
MODEL: READY (native Helios from scratch on CPU, context 128 tokens) in 0.06 s
SYSTEM STATUS: READY
```

With `helios.runtime: llama` and a working CUDA setup you see the Qwen GGUF load instead, for example:

```
MODEL: READY on CUDA (28/29 layers on GPU, CUDA model buffer 906 MB, port 127.0.0.1:8090) in 1.62 s
SYSTEM STATUS: READY
```

If the model or checkpoint is missing, the app still starts in `SYSTEM STATUS: READY WITHOUT MODEL`, shows the reason and the exact setting to fix, and lets you use commands such as `/help`, `/knowledge import` and `/settings`.

## Updating

Run `update.bat` (Windows) or repeat the pip and `setup_runtime.py` steps. Updates do not delete models, knowledge databases or conversations.

## Uninstalling

`uninstall.bat` removes only `.venv` after confirmation. Models, data, configuration and runtime files are kept; delete `models`, `data` and `runtime` manually if you want a full cleanup.

## Offline installation notes

After one successful installation and model download you can use Helios without internet. To provision offline in advance, copy the project folder including `.venv` (or wheels), `runtime/`, `models/`, and `data/models/embeddings/`, then keep `internet.enabled: false`. Embedding and model files are cached locally; no network is used during chat or retrieval.

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common failures (missing Python, runtime download errors, CUDA falling back to CPU, HTTP 403 from Wikipedia, port conflicts, QLoRA errors and more).
