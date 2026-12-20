# Models

Model weights are **not included** in this repository. This folder holds the Qwen GGUF registry and local model files at runtime.

## Default model: Helios from scratch

The default runtime is `helios.runtime: helios`. It loads a native Helios checkpoint from `models/helios/` (local, gitignored): the tokenizer at `models/helios/tokenizer.json` and checkpoints such as `models/helios/runs/prototype/checkpoints/step-015000`. Train it with `python -m helios_lm.train`; see [docs/HELIOS_FROM_SCRATCH.md](../docs/HELIOS_FROM_SCRATCH.md).

## Files

- `helios/` — native Helios tokenizer, checkpoints, training runs and evaluation reports (gitignored; local).
- `registry.json` — source of truth for optional Qwen GGUF models (used with `helios.runtime: llama`): id, name, family, parameter count, quantization, license and license URL, repository, filename, download URL, byte size, SHA-256, native/recommended context length, layer count and memory-plan inputs.
- `*.gguf` — downloaded weights (gitignored).
- `finetuned/` — optional LoRA training outputs (gitignored).
- `merged/` — optional manual merged models for export workflows (gitignored).

## Optional registered models (llama.cpp runtime)

| Id | Parameters | Quantization | Size | License |
|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | ~1.54B | Q4_K_M GGUF | 1,117,320,736 bytes | Apache-2.0 |
| `qwen2.5-0.5b-instruct-q4_k_m` | ~0.49B | Q4_K_M GGUF | 491,400,032 bytes | Apache-2.0 |

Both are downloaded from the official `Qwen/Qwen2.5-*-Instruct-GGUF` repositories on Hugging Face. See [MODEL_CARD.md](../MODEL_CARD.md) for full details, hashes, memory estimates, limitations and evaluation notes.

## Commands

```bat
.venv\Scripts\python.exe scripts\download_model.py --list
.venv\Scripts\python.exe scripts\download_model.py
.venv\Scripts\python.exe scripts\download_model.py --model-id qwen2.5-0.5b-instruct-q4_k_m
.venv\Scripts\python.exe scripts\download_model.py --verify
```

The downloader streams from the official URL, supports resuming partial downloads, verifies byte size and SHA-256, and refuses to mark a file ready if verification fails.

Inside Helios: `/model list`, `/model info [id]`, `/model switch <id>` (the target must be installed).

## Adding a model

Add a registry entry with accurate metadata and hashes, and document it in `MODEL_CARD.md`. Only add models whose license permits redistribution of the weights under their terms and whose GGUF source is official or trustworthy. Confirm it fits the target hardware via `/model info <id>` before recommending it. Never commit `.gguf` files; `.gitignore` excludes them.

## Licensing

Qwen2.5 models by Alibaba Qwen are Apache-2.0. Keep upstream license notices when redistributing weights. If you use fine-tuned adapters or merged models, you are responsible for compliance with the base model license and your training data licenses.
