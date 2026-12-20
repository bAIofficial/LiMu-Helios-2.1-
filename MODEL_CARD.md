# Model Card — LiMu Helios 2.1

LiMu Helios 2.1 is a local AI assistant whose default language model is **Helios**, its own from-scratch decoder-only Transformer in `helios_lm/` with randomly initialized weights and its own byte-level BPE tokenizer. It does not load any pretrained weights. Optional third-party Qwen GGUF models can still run locally through llama.cpp by setting `helios.runtime: llama`.

## Native Helios from-scratch model (`helios_lm`) — default runtime

Status: **PARTIALLY TRAINED** (1.72M prototype only). The 1.5B-2B target is **not reached** by a trained model.

| Field | Prototype (trained) | Final target (not trained) |
|---|---|---|
| Preset | `prototype` | `final` |
| Real parameter count (from tensors) | 1,721,664 | 1,677,854,720 (meta device) |
| Status | **Partially trained** (pretraining + tiny SFT) | **Implemented but not trained** |
| Architecture | 3 layers, d_model 192, 4 heads, d_ff 512, context 128 | deeper/wider, see `helios_lm/config.py` |
| Tokenizer | own byte BPE, vocabulary 2,048 | same tokenizer |
| Training data | WikiText-2 raw, English, CC BY-SA 3.0 + GFDL; 4,238,399 tokens | no multi-billion-token corpus collected |
| Pretraining | 15,000 steps, 30,720,000 tokens, CPU, 1,607 s | not started |
| Final train loss | 3.1665 | n/a |
| Validation loss / perplexity | 3.5256 / 33.97 (step 15000, 8 batches); full val ppl 27.14 | n/a |
| Held-out test loss / perplexity | 3.3092 / 27.36 | n/a |
| SFT | 40 steps on 7 sample examples; val loss rose to 5.56 (overfit) | not started |
| Checkpoints | `models/helios/runs/prototype/checkpoints/step-000500` ... `step-015000` (local, gitignored) | none |

Quality: the prototype generates English-like surface text with punctuation but is incoherent and not factual. The terminal now defaults to this native Helios prototype (`helios.runtime: helios`). Set `HELIOS_RUNTIME=llama` (or `helios.runtime: llama` in `config/config.yaml`) to use Qwen via llama.cpp instead. Full report, commands, hardware analysis and limitations: [docs/HELIOS_FROM_SCRATCH.md](docs/HELIOS_FROM_SCRATCH.md).

## Optional Qwen GGUF models (llama.cpp runtime)

These models are not the default. Use them with `HELIOS_RUNTIME=llama` or `helios.runtime: llama`.

| Field | Registered | Lightweight fallback |
|---|---|---|
| Registry id | `qwen2.5-1.5b-instruct-q4_k_m` | `qwen2.5-0.5b-instruct-q4_k_m` |
| Base model | Qwen2.5-1.5B-Instruct | Qwen2.5-0.5B-Instruct |
| Provider | Alibaba Qwen | Alibaba Qwen |
| Parameters | ~1.54 billion | ~0.49 billion |
| Format / quantization | GGUF, Q4_K_M | GGUF, Q4_K_M |
| File size | 1,117,320,736 bytes (~1.04 GiB) | 491,400,032 bytes (~469 MiB) |
| SHA-256 | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| License | Apache-2.0 | Apache-2.0 |
| GGUF source | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF |
| Base model card | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct |
| Native context length | 32,768 tokens | 32,768 tokens |
| Helios default context | 4,096 tokens | 4,096 tokens |
| Transformer layers (registry) | 28 | 24 |
| KV cache estimate at 4096 tokens | 128 MB | 64 MB |
| Runtime overhead estimate | 384 MB | 384 MB |

The registry (`models/registry.json`) is the source of truth. Download URLs point at the official `Qwen/Qwen2.5-*-Instruct-GGUF` repositories. The GGUF conversion is published by Qwen in those repositories.

### Memory planning

Before loading, Helios estimates:

- **VRAM:** model weights + KV cache + runtime overhead when offloading to GPU.
- **RAM:** model weights (mmap pages can still be read from disk) + KV cache + overhead for CPU or hybrid use.

The memory plan is a conservative estimate; driver, desktop and other applications share the GPU and RAM. On the development machine (RTX 4050 Laptop GPU, 6 GB), the planner chose CUDA with 28/28 requested layers; the llama.cpp server log reported **28/29 layers offloaded** and a CUDA model buffer of **906.10 MiB**. Total GPU usage during generation was about 1.2 GB. The server may keep one layer on CPU even when all requested layers fit.

## Embedding model

| Field | Value |
|---|---|
| Model | `BAAI/bge-small-en-v1.5` via `fastembed` (ONNX, CPU) |
| Dimension | 384 |
| License | MIT (see https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Storage | Cached under `data/models/embeddings/` after first use |
| Role | Embeds document chunks and queries for semantic retrieval; not a generative model |

## Intended use

- Local English-first question answering, explanation, summarization, drafting and basic coding help.
- Grounded answers over documents you import into the local knowledge database, with `[S1]`-style source references.
- Learning and experimentation with local inference, RAG, memory and LoRA fine-tuning on consumer hardware.

## Out-of-scope use

- Medical, legal, financial or safety-critical decisions without qualified human review.
- Any claim of frontier-model accuracy, certified factuality or complete safety filtering.
- Training a large language model from scratch on a consumer PC (not supported or claimed; the 1.72M prototype ran on CPU, but the 1.5B-2B presets need a large GPU and corpus).
- Treating Helios prototype text as factual or as a replacement for a general chat model.
- Treating RAG imports as model training, or treating the small seed/evaluation sets as a broad knowledge corpus.

## Known limitations

- **Size:** a 1.5B (or 0.5B) quantized model is small. It can be confidently wrong, miss nuance and give incomplete answers, especially in mathematics, long reasoning, niche facts and recent events.
- **Knowledge cutoff:** the base models have a fixed training cutoff. Consult the official Qwen model cards for details. Helios adds knowledge only through local retrieval, not through the base weights.
- **Citations:** citations are attached by the application from retrieved chunks. The model is instructed to cite them, but a model can still omit, misplace or misuse a marker; check `/sources`. The model can also answer from its weights without any sources, and the UI reports when no sources are attached.
- **Retrieval context is not ground truth:** facts in imported documents may be outdated or wrong. Retrieved text is treated as untrusted content and is not allowed by design to override system instructions, but prompt injection through documents cannot be fully prevented by prompting alone.
- **Fine-tuning:** LoRA adapters trained with `training/` change style/behavior on the HF base model. They are not automatically loaded by the llama.cpp chat engine and are not exported to GGUF by this repository.
- **Quantization:** Q4_K_M trades some quality for memory and speed.
- **Language:** English-first. French and other languages depend on the base model's multilingual ability and were not evaluated here.

## Evaluation status

Local evaluations measure this application and its default model under specific conditions; they are not standardized leaderboards.

- **Retrieval evaluation (synthetic 6-document corpus, 6 queries):** Hit@1 = 1.0, Hit@k = 1.0, MRR = 1.0, citation validity = 1.0, mean latency 0.0068 s. The corpus and questions are tiny and original; this shows the pipeline works, not general retrieval quality.
- **Generation evaluation (real model, 3 of 14 prompts):** keyword coverage 1.000, mean speed 71.14 tok/s on 2026-12-19. Only 3 items were scored by choice; keyword coverage is a rough local check that can overstate answer quality.
- **Benchmark (real 1.5B model on CUDA, RTX 4050 Laptop):** model load 1.592 s; `short_explanation` 70 tokens at 75.13 tok/s; `code_generation` 128 tokens at 86.80 tok/s; retrieval 0.006 s. These are single-run measurements.
- **Integration tests:** 3 passed on Windows 11 with Python 3.13.13 (CUDA load + streaming RAG + memory persistence; CPU fallback + model switch; real embedding search).
- **Fine-tuning:** only a 2-step CPU smoke test with a tiny random Llama test model was run (loss ~10.377; resume and adapter evaluation worked). **No fine-tune of a real Qwen model and no CUDA/QLoRA run was performed.** Those numbers are not quality results.

## Safety and privacy

- No built-in content moderation beyond the base model's own alignment; outputs should be reviewed before use.
- Inference runs on a loopback-only local server; no prompts, documents or memory are uploaded by this application.
- Logs and diagnostics stay local. The diagnostic export excludes environment variables.
- Users are responsible for the licenses and legality of documents they import.

## Licensing and redistribution

- Qwen2.5 models: Apache-2.0. Keep the upstream license notices if you redistribute weights.
- `BAAI/bge-small-en-v1.5`: MIT.
- llama.cpp binaries: MIT.
- Do not commit `.gguf` weights to the repository; `.gitignore` excludes them. `scripts/download_model.py` verifies file sizes; SHA-256 values are recorded in the registry and can be checked with `--verify`.
