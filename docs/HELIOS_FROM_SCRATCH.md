# LiMu Helios from-scratch language model

This document is the factual report for the independent Helios language model built in `helios_lm/`. Every number below comes from a real computation or a real file on the development machine (Windows 11, Python 3.13.13, Intel Core i7 16 logical cores, 16 GB RAM, NVIDIA RTX 4050 6 GB, PyTorch 2.16.0 **CPU build**, `torch.cuda.is_available() == False`).

## Status

| Item | Status |
|---|---|
| Helios Transformer architecture and BPE tokenizer | **IMPLEMENTED** |
| 1.5B-2B target architecture (`final`: 1,677,854,720 parameters, verified on the meta device) | **IMPLEMENTED BUT NOT TRAINED** |
| Stages `100m` (100,685,568), `300m` (299,942,912), `500m` (492,893,440), `1b` (986,291,712) | **IMPLEMENTED BUT NOT TRAINED** |
| Prototype model (1,721,664 parameters) | **PARTIALLY TRAINED** |
| 1.5B-2B target reached by an actually trained model | **NOT REACHED** |
| Terminal integration of the native runtime | **IMPLEMENTED AND VERIFIED** (the prototype is selectable; Qwen is still the default runtime because the prototype is far too small to replace a chat model) |

Overall project status: **PARTIALLY TRAINED (small prototype only; 1.5B-2B target not reached).**

## What the model is

`helios_lm/model.py` implements a decoder-only Transformer with randomly initialized weights:

- token embedding and output projection (tied by default), no bias terms;
- RMSNorm before attention and feed-forward layers, plus a final RMSNorm;
- rotary positional embeddings (RoPE, theta 10000);
- causal multi-head self-attention with grouped-query attention and `scaled_dot_product_attention`;
- SwiGLU feed-forward layers;
- residual connections;
- causal next-token cross-entropy loss;
- autoregressive generation with a KV cache, temperature, top-k, top-p and repetition penalty;
- optional gradient checkpointing for training;
- no pretrained weights are loaded anywhere.

`helios_lm/tokenizer.py` is Helios's own byte-level BPE tokenizer. It starts from 256 byte tokens plus four special tokens (`<|pad|>`, `<|endoftext|>`, `<|user|>`, `<|assistant|>`) and learns merges on the English training corpus. It does not use any pretrained tokenizer.

### Parameter counts (real, not labels)

`python -m helios_lm.model` instantiates every preset on PyTorch's meta device and sums the actual tensor shapes. The analytic estimate and the instantiated count match exactly for every preset:

| Preset | Configured estimate | Instantiated (meta device) | Match | In 1.5B-2B range |
|---|---|---|---|---|
| `prototype` | 1,721,664 | 1,721,664 | yes | no |
| `100m` | 100,685,568 | 100,685,568 | yes | no |
| `300m` | 299,942,912 | 299,942,912 | yes | no |
| `500m` | 492,893,440 | 492,893,440 | yes | no |
| `1b` | 986,291,712 | 986,291,712 | yes | no |
| `final` | 1,677,854,720 | 1,677,854,720 | yes | **yes** |

The meta-device counts are configured architectures, not trained models. Only `prototype` has trained weights.

Prototype breakdown (counted from `model.parameters()`):

| Component | Parameters |
|---|---|
| Token embedding (output projection tied) | 393,216 |
| Attention (Q, K, V, O projections, 3 layers) | 442,368 |
| Feed-forward SwiGLU (3 layers) | 884,736 |
| RMSNorm weights | 1,344 |
| Output projection (tied to embedding) | 0 (shared) |
| **Total trainable** | **1,721,664** |
| Frozen / unused | 0 |

## English pretraining data

Pipeline: `helios_lm/data.py` (fetch with HTTP Range resume, SHA-256 file records, disk-space checks, cleaning, heuristic English filter, document and paragraph deduplication, quality filters, byte-BPE tokenization into `uint16` shards, versioned manifest, JSONL logs, incremental skip by document hash).

Source actually downloaded and used: **WikiText-2 (raw), `Salesforce/wikitext` on Hugging Face**, English Wikipedia subset, license **CC BY-SA 3.0 and GFDL**.

| Raw file | Bytes | SHA-256 |
|---|---|---|
| `train-00000-of-00001.parquet` | 6,357,543 | `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7` |
| `validation-00000-of-00001.parquet` | 657,209 | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| `test-00000-of-00001.parquet` | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |

Filtering results (real counts from `data/helios/cleaned/wikitext2/filter_summary.json`):

| Metric | Value |
|---|---|
| Raw rows read | 44,836 |
| Accepted documents | 17,480 |
| Rejected documents | 27,356 |
| Rejected: empty | 15,717 |
| Rejected: too short (< 200 chars) | 11,593 |
| Rejected: not English (heuristic) | 31 |
| Rejected: other quality rules | 15 |
| Accepted text | 12,610,483 characters (12.0 MB), 2,007,031 words |

The English check is a documented heuristic (ASCII letter ratio >= 0.92, non-ASCII ratio <= 0.08, English stopword ratio >= 0.15). It is not a statistical language-ID model. Deduplication uses normalized document SHA-256 plus paragraph-level line dedup.

Tokenized dataset version `helios-en-wikitext2-v1` (tokenizer vocabulary 2,048, 1,788 merges learned from 1.5M characters, 26,141 unique word chunks):

| Split | Documents | Tokens |
|---|---|---|
| train | 14,269 | 3,465,210 |
| val | 1,494 | 361,234 |
| test | 1,717 | 411,955 |
| **Total** | **17,480** | **4,238,399** |

The tokenizer round-trip was checked on normal English text (`decode(encode(text)) == text`).

Additional source definitions are registered (`tiny_stories`, English, CDLA-Sharing-1.0) but were not downloaded or used. FineWeb, Common Crawl, Fandom, Wikipedia XML dumps, scientific publications and RSS feeds were **not** collected in this stage. The pipeline code supports registered HTTP file sources and local JSONL instruction data; it does not yet implement streaming FineWeb/Common Crawl/Fandom collectors.

## Real pretraining run (prototype)

Command:

```bash
python -m helios_lm.train --config prototype --data-dir data/helios/processed/helios-en-v1 \
  --tokenizer models/helios/tokenizer.json --run-dir models/helios/runs/prototype \
  --batch-size 16 --seq-len 128 --max-steps 5000 --lr 1e-3 --min-lr 1e-4 \
  --warmup-steps 250 --weight-decay 0.01 --eval-interval 500 --eval-batches 8 \
  --save-interval 500 --log-interval 100 --sample-every 500
```

Real results (from `models/helios/runs/prototype/final_summary.json`, `train_log.jsonl`, `eval_log.jsonl`):

| Metric | Value |
|---|---|
| Architecture | Helios decoder-only Transformer, `prototype` preset |
| Actual parameters (all trainable) | 1,721,664 |
| Frozen parameters | 0 |
| Device / dtype | CPU (PyTorch 2.16.0+cpu), float32 |
| Optimizer | AdamW, beta (0.9, 0.95), weight decay 0.01, grad clip 1.0 |
| Learning rate | cosine schedule, 1e-3 -> 1e-4, warmup 250 steps |
| Steps completed | 15,000 (first run 5,000, resumed run 10,000 to step 15,000) |
| Tokens processed | 30,720,000 (8.87 passes over the 3.47M-token training split) |
| Elapsed time | 543.7 s + 1,063.3 s = 1,607.0 s (about 26.8 minutes) |
| Throughput | 18,834 tokens/s (first run), 19,261 tokens/s (resumed run) |
| Final training loss (step 15000, 16x128 batch) | 3.1665 |
| Validation loss at step 15000 (8 batches, 16,384 tokens) | 3.5256 |
| Validation perplexity at step 15000 | 33.97 |
| Validation token accuracy at step 15000 | 0.327 |
| Checkpoints | `models/helios/runs/prototype/checkpoints/step-000500` ... `step-015000` (30 checkpoints, each verified with SHA-256 on load) |
| GPU memory | not applicable on the CPU build |

Training-progress checkpoints (real validation loss): step 500: 4.5569 (ppl 95.29); step 1000: 4.1770 (65.17); step 2000: 3.9309 (50.95); step 3000: 3.7921 (44.35); step 4000: 3.6717 (39.32); step 5000: 3.6248 (37.52); step 7500: 3.6897 (40.03); step 10000: 3.6000 (36.60); step 12500: 3.5467 (34.70); step 15000: 3.5256 (33.97). The resumed run started from `step-005000` with `--resume auto --max-steps 15000`; it loaded step 5,000 and continued to 15,000. Resume from checkpoint was also verified in the unit tests.

## Held-out evaluation (independent script)

`python -m helios_lm.evaluate --checkpoint models/helios/runs/prototype/checkpoints/step-015000 --data-dir data/helios/processed/helios-en-v1 --max-batches 8 --batch-size 4 --seq-len 128 --max-new-tokens 64`

Report: `models/helios/runs/prototype/eval-pretrain-step15000.json` (integrity valid). The step-5000 report is `eval-pretrain.json` (val loss 3.4147, ppl 30.41; test loss 3.3685, ppl 29.04).

At step 15,000:

| Split | Loss | Perplexity | Token accuracy |
|---|---|---|---|
| val (held-out, never trained on) | 3.3010 | 27.14 | 0.379 |
| test (held-out, never trained on) | 3.3092 | 27.36 | 0.350 |

Real generated samples (sampling temperature 0.8, top-k 40, top-p 0.95, seed 1234; all prompts shown, not cherry-picked):

- `The history of` -> ` the Old Kingdom in 1728 and the first-class date from the Belgian state of Great Britain . To the end of the Spanish Civil War was buried at the Labour Party in 1838 .`
- `In 1990, the` -> ` tour , he was absent in 1932 . He was announced on March 8 , 1952 to her father , San Greenbrands to the American Film Festival .`
- `Photosynthesis is the process by which` -> ` the inclusion of an independent , the source of a liquidate , the constitution is littered with how it is often merely used by the " rotation " and the " talent of his poetic " . This`
- `The Roman Republic was` -> ` the time about the British constitution . The Catechism was dedicated to the war efforts to the state on 15 April , in August , with the conquest of the Roman Catholic Church of Scotland , and there of the Government of Croatia . This`
- Chat format `What is photosynthesis?` -> `pite looking over over 100,000 copies , 1,600 m ( 9,170 ft ) were a major dominance of the volunteers . The victims were able to take over . Around the same time , the game is a d`
- Chat format `Explain what a computer program is in one sentence.` -> `moneth Terrorist , which is the task of cheap tree .`

(At step 5,000, the same prompts gave shorter fragments such as ` the maximum-gun-campus of the DVD .`; the step-5000 report is kept in `eval-pretrain.json`.)

Interpretation: at 15,000 steps the 1.72M model writes longer English-like sentences with punctuation, but the content is invented and often changes topic, and it does not answer questions. These samples are shown as measured. Lower perplexity is real, but it does not mean the model reasons or answers questions correctly.

## Instruction fine-tuning (SFT) stage

- Data: `datasets/training/sample_sft_train.jsonl` (7 examples) and `sample_sft_validation.jsonl` (2 examples), tokenized with Helios special tokens: 391 training tokens, 79 validation tokens. This is a tiny sample originally designed for the LoRA pipeline, not a real instruction corpus.
- Command: `python -m helios_lm.train --config prototype --data-dir data/helios/processed/sft-sample ... --max-steps 40 --batch-size 2 --seq-len 32 --lr 3e-4 --init-from models/helios/runs/prototype/checkpoints/step-005000 --run-dir models/helios/runs/prototype-sft`.
- Real result: 40 steps, 2,560 tokens, loss 5.59 -> 1.52 on the training windows; validation loss on the held-out English WikiText-2 split rose from 3.62 to 5.56 (perplexity 260.5). SFT genuinely updated the weights, but with 7 examples it overfits and degrades general language modelling. The generated text repeats memorized fragments of the sample answers (for example `The Moon shows phases...`). It is not a usable instruction-following model.
- Report: `models/helios/runs/prototype-sft/eval-sft.json`.
- Status: **PARTIALLY TRAINED** (pipeline verified, not useful quality).

## Why 1.5B-2B is not trained here

The target architecture exists and its real parameter count is 1,677,854,720 (inside 1.5B-2B). Training it needs resources this PC does not have:

- **Memory:** 1.68B parameters in bf16 weights are about 3.4 GB. AdamW keeps fp32 master weights, first and second moments: roughly 27 GB more, plus activations. Even with gradient checkpointing and CPU offload, a 6 GB RTX 4050 cannot hold a standard mixed-precision 1.7B training state in VRAM; a 24 GB GPU is the practical minimum, and 40-80 GB is comfortable. System RAM on this machine is 16 GB total and was often under 2 GB free during this work.
- **Compute:** a usual pretraining budget is about 20 tokens per parameter, i.e. roughly 34 billion tokens for 1.7B parameters. That is about 6 x N x D = 6 x 1.7e9 x 3.4e10 ≈ 3.5e20 floating-point operations. This machine's measured CPU speed on the 1.7M prototype was 18.8k tokens/s; scaling to 1.7B (about 1,000x more compute per token) would need tens of years. A laptop RTX 4050 at an optimistic 10 TFLOP/s effective would still need on the order of months of continuous training, and the installed PyTorch build has no CUDA support.
- **Free environments:** free Colab (T4 16 GB) and Kaggle (P100 16 GB) sessions are time-limited and have less memory than a standard 1.7B AdamW run needs; they can realistically train the 100M-300M stages with a good dataset and time budget, not full 1.7B. No free GPU service was accessed in this work, and free access is not unlimited or guaranteed.
- **Data:** the full target needs 10s-100s of billions of English tokens (for example FineWeb or Wikipedia dumps). The 4.24M-token local dataset is enough for the prototype only.

What is needed to continue: a CUDA PyTorch build, a GPU with at least 24 GB VRAM (or multi-GPU / cloud credits), a multi-billion-token licensed English corpus, and days-to-weeks of compute. The stage presets (`100m`, `300m`, `500m`, `1b`, `final`) are ready for `python -m helios_lm.train --config <preset>` on such hardware.

## Integration with the existing application

- `core/helios_backend.py` loads a Helios checkpoint and exposes the same streaming backend interface as llama.cpp. It formats chat messages with Helios's `<|user|>` / `<|assistant|>` tokens and streams decoded text with real token counts and speed.
- `core/engine.py` uses this backend when `helios.runtime: helios` (or `HELIOS_RUNTIME=helios`). The default `config.yaml` now uses `runtime: helios`, so `run.bat` / `python main.py` loads the trained prototype. The Qwen GGUF models through llama.cpp are still available: set `HELIOS_RUNTIME=llama` or `helios.runtime: llama`. The prototype has only 1.7M parameters, so its answers are low quality.
- Terminal start-up, `/info`, the menu and profiles show the native backend when it is active. The menu, commands, installer and existing training/LoRA code were not rebuilt. The memory-plan and model-list commands still describe the llama.cpp registry.
- The prototype has a 128-token context. When the full chat prompt (system prompt and history) is too long, the backend drops it and sends only the last user message in the `<|user|> ... <|assistant|>` format. It keeps about half of the context for the reply. Chat answers from the prototype are short and low quality. This is a model limitation, not a display bug.

To use the trained prototype in the terminal:

```bat
run.bat
```

The default `config.yaml` already has `helios.runtime: helios` and `helios.checkpoint: models/helios/runs/prototype/checkpoints/step-015000`. To use Qwen GGUF models instead, set `HELIOS_RUNTIME=llama` or `helios.runtime: llama`.

## Reading the checkpoints

Checkpoints are written under `models/helios/runs/...` and are ignored by git (they are large local artifacts). Each checkpoint folder contains:

- `model.pt` (weights), `optimizer.pt` (AdamW state), `training_state.pt` (step, tokens seen, RNG state);
- `config.json`, `tokenizer.json`;
- `manifest.json` (file sizes and SHA-256 hashes, parameter counts, breakdown, training args, dataset version, environment).

Verify and inspect:

```bash
python -c "from helios_lm.checkpoint import verify_checkpoint; print(verify_checkpoint('models/helios/runs/prototype/checkpoints/step-015000'))"
python -m helios_lm.generate --checkpoint models/helios/runs/prototype/checkpoints/step-015000 --prompt "The history of" --max-new-tokens 40
```

## Commands

```bash
# Data
python -m helios_lm.data sources
python -m helios_lm.data fetch --source wikitext2 --data-dir data/helios
python -m helios_lm.data filter --source wikitext2 --data-dir data/helios
python -m helios_lm.tokenizer --corpus data/helios/cleaned/wikitext2/train.jsonl --output models/helios/tokenizer.json --vocab-size 2048 --sample-characters 1500000
python -m helios_lm.data tokenize --source wikitext2 --data-dir data/helios --tokenizer models/helios/tokenizer.json --out data/helios/processed/helios-en-v1 --version helios-en-wikitext2-v1
python -m helios_lm.data prepare-sft --train datasets/training/sample_sft_train.jsonl --validation datasets/training/sample_sft_validation.jsonl --tokenizer models/helios/tokenizer.json --out data/helios/processed/sft-sample

# Architecture verification (meta device, no training)
python -m helios_lm.model

# Training and resume (resume=auto finds the latest checkpoint in the run folder)
python -m helios_lm.train --config prototype --data-dir data/helios/processed/helios-en-v1 --tokenizer models/helios/tokenizer.json --run-dir models/helios/runs/prototype --batch-size 16 --seq-len 128 --max-steps 5000
python -m helios_lm.train --config final ...   # needs a GPU with >= 24 GB VRAM for a real run

# Evaluation and generation
python -m helios_lm.evaluate --checkpoint <checkpoint-dir> --data-dir data/helios/processed/helios-en-v1 --output <report.json>
python -m helios_lm.generate --checkpoint <checkpoint-dir> --prompt "The history of" --max-new-tokens 64
```

Training needs the packages in `requirements-training.txt` (PyTorch, NumPy, psutil; `pyarrow`/`pandas` only for parquet datasets). Tokens for sampling use Helios's tokenizer.

## Limitations and remaining work

- **Not trained:** 100M, 300M, 500M, 1B and final 1.7B presets. Only the 1.72M prototype has real weights.
- **Data:** only WikiText-2 (4.24M tokens) was used. FineWeb, Common Crawl, Fandom, Wikipedia XML dumps and larger instruction datasets are not collected yet. The current English filter is heuristic.
- **Quality:** the prototype is far from usable as an assistant: it produces locally fluent but incoherent text. Real generation evaluation scores (grammar, instruction following, reasoning) are not claimed; only held-out loss/perplexity/accuracy and raw sample statistics are measured.
- **SFT:** ran on 7 examples and overfits; a real-sized licensed instruction dataset and longer training are needed.
- **Default model:** the terminal defaults to the native Helios prototype. Qwen GGUF models remain available through llama.cpp with `HELIOS_RUNTIME=llama`.
- **Hardware:** this machine has no CUDA PyTorch build; the prototype was trained on CPU. GPU training code paths (mixed precision, gradient checkpointing) exist and are written for PyTorch AMP but were not executed on a GPU here.
- **Free computing:** Colab/Kaggle compatibility is therefore untested; the scripts are plain PyTorch and can be run in a notebook or `!python -m helios_lm.train ...` cell on those services.
