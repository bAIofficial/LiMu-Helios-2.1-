# Training and Evaluation Guide

This guide covers the separate fine-tuning pipeline in `training/`. Read the concepts first: the terms are often confused, and LiMu Helios does not blur them.

## Pretraining vs fine-tuning vs RAG

| | Pretraining | Fine-tuning (this repo: LoRA/QLoRA SFT) | RAG (knowledge database) |
|---|---|---|---|
| What changes | All model weights, from random initialization | A small set of adapter weights on top of an existing model | Nothing in the model; documents are stored and retrieved |
| Data scale | Trillions of tokens | Hundreds to thousands of curated examples here | Any number of documents |
| Hardware | Data-center cluster; **not possible on a consumer PC** | A single consumer GPU for small models (QLoRA/4-bit); CPU is very slow | CPU is enough |
| Purpose | Build a base language model | Adapt style, format, task behavior | Add facts and sources that can be updated and cited |
| In Helios | Never done or claimed | `training/train.py` | `scripts/import_sources.py`, `/knowledge import`, `/knowledge update` |

Fine-tuning on a small dataset does **not** reliably teach new factual knowledge and can make a model forget or hallucinate. For facts, use RAG. Fine-tuning adapters produced here are saved in Hugging Face format; the llama.cpp chat engine does not load them automatically and this repository does not export them to GGUF.

## Dependencies and hardware reality

```bash
pip install -r requirements-training.txt
```

- Installs CPU PyTorch 2.16.0, Transformers 5.27.1, PEFT 0.22.0, Datasets 5.2.0, Accelerate 1.16.0, safetensors and Jinja2.
- **CUDA training:** install the CUDA PyTorch build first, for example `pip install torch --index-url https://download.pytorch.org/whl/cu128` (check the current URL at https://pytorch.org/get-started/locally/). `finetune.py` selects CUDA automatically when `torch.cuda.is_available()`.
- **QLoRA** requires CUDA + `bitsandbytes`. `bitsandbytes` is intentionally not in `requirements-training.txt`; on native Windows it is commonly unavailable or unstable. Use WSL2/Linux with CUDA for QLoRA, or use LoRA in fp16/bf16 on the GPU. If QLoRA is selected without CUDA the script stops with a clear error and does not silently substitute LoRA.
- **On the development machine** only a CPU PyTorch build was installed (`torch.cuda.is_available()` was False). No CUDA fine-tune and no QLoRA run was performed.

Practical guidance for an RTX 4050 6 GB:

- QLoRA (4-bit base) is the realistic way to fine-tune Qwen2.5-1.5B-Instruct on a 6 GB GPU; it was not verified here.
- LoRA on Qwen2.5-0.5B-Instruct in bf16/fp16 with a short sequence length is the simpler GPU alternative.
- CPU LoRA is usable only for pipeline tests with tiny models or very few steps.

## Dataset formats

Input JSONL records may use any of these shapes:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"instruction": "...", "input": "optional extra context", "output": "..."}
{"prompt": "...", "response": "..."}
{"user": "...", "assistant": "..."}
```

Cleaning rules: roles alternate starting with `user` and ending with `assistant`; content must be non-empty; records shorter than `min_chars` (default 200) or longer than `max_chars` (default 20000) are dropped; duplicates are removed by normalized content hash; invalid records are counted with an error message. Unknown roles and non-string content are rejected.

Prepare and split a dataset:

```bash
python training/clean_dataset.py datasets/training/sample_sft.jsonl --output datasets/processed/clean.jsonl
python training/prepare_dataset.py --input datasets/training/sample_sft.jsonl --output-dir datasets/training/split --validation-ratio 0.2 --seed 42
python training/tokenize.py --file datasets/training/sample_sft_train.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --max-length 512
```

The included sample has 10 raw records: 9 kept, 1 dropped as too short ("Bonjour."), split deterministically (seed 42) into 7 train and 2 validation records. It is a pipeline sample, not a serious fine-tuning dataset. The generated `split/` folder is gitignored; the prepared `sample_sft_train.jsonl` and `sample_sft_validation.jsonl` are tracked.

## Running LoRA / QLoRA fine-tuning

Config: `training/training_config.yaml`. Defaults: LoRA `r=16`, `alpha=32`, dropout 0.05, target modules `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`, learning rate 2e-4, cosine schedule, warmup ratio 0.03, 1 epoch, batch size 1, gradient accumulation 8, max sequence length 512, `precision: auto` (bf16/fp16 on CUDA where supported, fp32 on CPU), gradient checkpointing on.

```bash
# Default: LoRA on Qwen2.5-0.5B-Instruct
python training/train.py

# With overrides
python training/train.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --train-file datasets/training/sample_sft_train.jsonl \
  --validation-file datasets/training/sample_sft_validation.jsonl \
  --output-dir models/finetuned/helios-sft-v1 \
  --max-steps 5 --save-steps 1 --precision fp32
```

CLI options: `--method {lora,qlora}`, `--base-model`, `--train-file`, `--validation-file`, `--output-dir`, `--max-steps`, `--epochs`, `--learning-rate`, `--max-seq-length`, `--precision {auto,fp32,fp16,bf16}`, `--save-steps`, `--gradient-accumulation-steps`, `--no-gradient-checkpointing`, `--resume-from-checkpoint PATH`, `--print-config`.

Outputs under the output directory:

- `adapter/` — trained PEFT LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`).
- `tokenizer/` — tokenizer files used.
- `checkpoint-N/` — Trainer checkpoints at `save_steps` (and final state).
- `trainer_state.json` / trainer logs — loss and step history.
- `training_manifest.json` — base model, method, precision, device, trainable/total parameters, train/eval metrics, checkpoint path, package versions, config snapshot. Values come from the actual run.

Checkpoint note: with the default sample (7 training records, batch 1 × accumulation 8 = 1 optimizer step), `save_steps: 25` writes no intermediate step checkpoint; the final adapter is still saved. Use `--save-steps 1` and/or more steps to exercise checkpoints.

Resume:

```bash
python training/train.py --resume-from-checkpoint models/finetuned/helios-sft-v1/checkpoint-1
```

### What was verified here

A real CPU LoRA run was executed with a tiny random test model (`hf-internal-testing/tiny-random-LlamaForCausalLM`) for 2 optimizer steps:

```bash
python training/train.py --base-model hf-internal-testing/tiny-random-LlamaForCausalLM \
  --train-file datasets/training/sample_sft_train.jsonl --validation-file "" \
  --output-dir data/training_smoke/run1 --max-steps 2 --epochs 1 \
  --save-steps 1 --gradient-accumulation-steps 1 --no-gradient-checkpointing \
  --precision fp32 --max-seq-length 128 --learning-rate 0.001
```

Results: 11,776 trainable parameters out of 1,044,048; loss about 10.377; `adapter/`, `tokenizer/`, `checkpoint-1`, `checkpoint-2`, `trainer_state.json` and `training_manifest.json` were written. Resuming from `checkpoint-1` completed. `evaluate.py --mode adapter` reported mean cross-entropy 10.374 and perplexity 32,016.6 on 2 validation samples. Because the model is a random tiny test model, these numbers only show that the pipeline executes.

**Not verified:** fine-tuning Qwen2.5-0.5B/1.5B on real data, any CUDA fine-tune, any QLoRA run, or training quality. Do not present tiny-model smoke numbers as language-model quality results.

## Evaluation

```bash
# Retrieval metrics on the isolated 6-document synthetic corpus
python training/evaluate.py --mode retrieval

# Real generation keyword coverage (limit optional)
python training/evaluate.py --mode generation --limit 5

# Benchmark: two real generations plus retrieval; needs a loaded model
python training/evaluate.py --mode benchmark

# Adapter evaluation: validation cross-entropy and perplexity
python training/evaluate.py --mode adapter \
  --base-model hf-internal-testing/tiny-random-LlamaForCausalLM \
  --adapter data/training_smoke/run1/adapter \
  --data datasets/training/sample_sft_validation.jsonl \
  --max-samples 2 --max-length 128
```

Metrics and limits:

- **Retrieval:** Hit@1, Hit@k, MRR, citation validity (cited labels exist and cited text is in context) and mean latency. The default corpus has 6 documents and 6 queries, so perfect scores show the mechanism works, not broad retrieval quality.
- **Generation:** items scored/available, keyword coverage (rough reference-keyword matching), per-category scores, mean tokens/s. It is not a standardized benchmark; low coverage does not always mean a wrong answer, and high coverage can hide errors.
- **Benchmark:** model load time, two real generation timings (tokens, seconds, tokens/s, first-token latency), retrieval timing and system snapshot. Measured at run time on the current machine.
- **Adapter:** mean cross-entropy loss on assistant tokens and perplexity (`exp(mean CE)`); only meaningful with the matching base model and validation data.

Reports are JSON files under `data/reports/`; compare model versions only on the same questions, context and generation settings.

## Using an adapter in a GGUF chat engine

The terminal uses llama.cpp and GGUF files. LoRA adapters produced by this pipeline are PEFT adapters for the Hugging Face model and are not compatible with `llama-server` as-is. To use one in llama.cpp you would need a manual export step, for example merging the adapter into the HF base model (`peft` `merge_and_unload`) and converting the merged model with llama.cpp's `convert_hf_to_gguf.py` and quantizing it, or converting the adapter with llama.cpp's LoRA conversion tooling where supported. Those tools are not bundled and this export path was **not implemented or verified** in this release. Until you do that and point Helios at a GGUF file, training outputs have no effect on terminal answers.

## Custom datasets, privacy and licenses

- Use data you have the right to train on. Respect licenses, consent and privacy; do not put personal or confidential data into datasets you share.
- Prefer concrete, high-quality demonstrations over large noisy collections. Keep a held-out validation split.
- Training happens locally using Hugging Face libraries; datasets may be downloaded from the Hugging Face Hub if you name a remote model id. Set `HF_TOKEN` only if needed for gated models; never commit tokens.
- Keep large datasets and outputs out of Git (`datasets/raw/`, `models/finetuned/` are ignored).
