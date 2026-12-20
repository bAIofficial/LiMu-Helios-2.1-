# Data Sources and Licensing

LiMu Helios 2.1 does not bundle a large knowledge corpus, raw Wikipedia dumps, Fandom dumps or third-party datasets. It ships small original test/evaluation files and scripts to import data you choose.

## Included in this repository

| Path | Content | Count | License / origin |
|---|---|---|---|
| `datasets/seed/` | Four short seed notes written for this project: Python, the Roman Republic, photosynthesis, retrieval vs fine-tuning | 4 documents (6 chunks) | CC0-1.0, original for LiMu Helios 2.1 |
| `datasets/eval/retrieval_corpus.jsonl` | Short reference notes used only for isolated retrieval evaluation (Python, SQLite FTS5, Roman Republic, photosynthesis, Ganymede, TCP/IP) | 6 documents | CC0-1.0, original |
| `datasets/eval/retrieval_questions.jsonl` | Evaluation queries with expected document titles | 6 queries | CC0-1.0, original |
| `datasets/eval/generation_eval.jsonl` | Generation prompts with reference keywords across 9 categories (history 2, science 2, technology 2, programming 2, mathematics 1, logical reasoning 1, context retention 2, general knowledge 1, language 1) | 14 prompts | CC0-1.0, original |
| `datasets/training/sample_sft.jsonl` | Tiny sample SFT records written for the project | 10 raw records (9 kept, 1 too short) | CC0-1.0, original |
| `datasets/training/sample_sft_train.jsonl` / `sample_sft_validation.jsonl` | Prepared split of the sample SFT data (seed 42) | 7 train / 2 validation | CC0-1.0, original |
| `datasets/sources.json` | Source definitions (URLs, license labels, categories, item caps) | 2 update sources, 1 local preset | Metadata only |

These files exist to test and demonstrate the pipeline. **They are not a general knowledge corpus and are not enough to make Helios broadly knowledgeable.** Broader knowledge comes from the language model (the trained Helios prototype is very small) and from documents you import.

## Helios from-scratch pretraining data

| Dataset | Source | License | Local size |
|---|---|---|---|
| WikiText-2 (raw), used for the trained `prototype` tokenizer and model | https://huggingface.co/datasets/Salesforce/wikitext (`wikitext-2-raw-v1`), English Wikipedia | CC BY-SA 3.0 and GFDL | 44,836 raw rows; 17,480 accepted English documents; 12,610,483 characters; 4,238,399 tokens (`helios-en-wikitext2-v1`) |
| TinyStories (registered, not downloaded) | https://huggingface.co/datasets/roneneldan/TinyStories | CDLA-Sharing-1.0 | 0 bytes |
| `datasets/training/sample_sft_*.jsonl` (Helios SFT sample) | Written for this project | CC0-1.0, original | 7 train / 2 validation examples; 391 / 79 tokens |

Downloaded files, their SHA-256 hashes, filtering counts and licenses are recorded in `data/helios/` (raw, cleaned, logs) and in `data/helios/processed/helios-en-v1/manifest.json`. These local data directories are not committed to git. WikiText-2 text is not redistributed in the repository; download it with `python -m helios_lm.data fetch --source wikitext2`.

## External components and their licenses

| Component | Use | License / terms | Link |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct GGUF | Optional fallback language models for the llama.cpp runtime (`HELIOS_RUNTIME=llama`); downloaded separately | Apache-2.0 | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF |
| `BAAI/bge-small-en-v1.5` via FastEmbed | Local embeddings (downloaded separately by fastembed) | MIT | https://huggingface.co/BAAI/bge-small-en-v1.5 |
| llama.cpp release `b13525` | Local inference server binaries (downloaded separately) | MIT | https://github.com/ggml-org/llama.cpp |
| FastEmbed | ONNX embedding runtime | Apache-2.0 | https://github.com/qdrant/fastembed |
| Python dependencies (`requirements.txt`, `requirements-dev.txt`, `requirements-training.txt`) | Runtime, testing, optional training | Respective upstream licenses | See package metadata |

Check the upstream license and model card at the listed links before redistribution. License labels recorded in Helios metadata are informational and are not legal advice.

## Optional knowledge sources

Helios supports broad categories of English knowledge, but **nothing below is included in the repository**. You must obtain the data yourself and respect each source's license, terms of service, robots/API policy and rate limits.

### Wikipedia

- **XML dumps** (`scripts/import_wikipedia.py`): English Wikipedia dumps from https://dumps.wikimedia.org/enwiki/ are licensed CC BY-SA 4.0. The importer keeps title, page id, article URL, revision timestamp, license label, language, category, import date and content hash, and converts wikitext to plain text. Attribution and share-alike obligations apply to imported text.
- **Live API updates** (`wikipedia_featured` in `datasets/sources.json`): uses the public MediaWiki API with `max_items` capped at 2 by default. On the development network, Wikimedia returned HTTP 403 ("Please respect our robot policy"); the failure is reported and logged. If your network is also blocked, use XML dumps or import Wikipedia pages you are permitted to save.
- **What was actually tested:** the importer was tested on a synthetic two-page XML fixture (main-namespace article stored, talk page skipped). No full dump was downloaded or processed.

### RSS/Atom feeds and public APIs

`scripts/update_knowledge.py` and `/knowledge update` accept `feed` sources defined in `datasets/sources.json` and parse RSS 2.0 / Atom with ElementTree. The repository configures `arxiv_ai` (arXiv cs.AI API; metadata and abstracts only, with links to papers; arXiv API terms apply). In this release, a live `--source arxiv_ai --limit 2` run fetched and stored 2 recent abstracts in a separate test data directory. arXiv content is not redistributed in this repository.

To add a feed, edit `datasets/sources.json` (or a local copy) and record its name, URL, license label and category. Respect API terms and rate limits; the default cap is 5 items per source and 30-day age filtering can be configured.

### Technology and computer science

Use official documentation and educational resources with licenses that permit your use (for example Python docs, MDN, Rust docs, vendor docs). Import local files or permitted URLs with:

```bash
python scripts/import_sources.py --path docs/ --source-name "Python documentation" --license "PSF-2.0" --category "Technology"
```

### Human history, science and general education

Use public-domain, CC-licensed or otherwise permitted sources (for example museum, university, government or open textbook material). Preserve source URLs, licenses and publication dates. Imported historical text should keep context and distinguish established facts from debated interpretations; Helios does not verify historical claims automatically.

### Fandoms and fictional universes

Fandom wikis and franchise communities often use different licenses (for example CC BY-SA on some wikis, all-rights-reserved on others). Do not assume all content is redistributable. Only import content whose license or permission covers your use, keep attribution and share-alike terms, and respect website terms and robots policies.

### Tools for importing your own material

- `scripts/import_sources.py --path <file-or-folder> [--license ...] [--source-name ...] [--category ...]`
- `scripts/import_sources.py --url <public-http-url> --license ...` (requires `internet.enabled: true`; blocks private/loopback hosts and non-http schemes)
- `/knowledge import <path-or-url> [--license ...] [--source-name ...] [--category ...]`
- `scripts/import_wikipedia.py --dump <enwiki.xml.bz2> --limit N`

## Metadata preserved per document

Every stored document records: title, source name, original URL (if any), license label, publication date (if available), import date, language, category, content hash and a stable document id. Chunks are linked to their document. Duplicate documents are detected by content hash and, for URLs, by canonical source identity; re-importing the same content is reported as a duplicate.

## Recent information vs model knowledge vs local knowledge

Helios keeps these three tiers separate:

1. **Model weights** — fixed at training time; never updated by importing documents.
2. **Local knowledge database** — documents you imported, retrievable offline, with sources and dates.
3. **Recent online updates** — optional, explicitly triggered, fetched from permitted sources and then stored locally as dated items.

Offline local knowledge is not automatically current. Helios never invents publication dates or source URLs; missing values stay empty and are displayed as "no URL" or "local document".

## Removing imported data

Imported knowledge lives under `data/` (by default `data/knowledge.db` and `data/models/embeddings/`). Delete or replace `data/knowledge.db` to remove imported documents. To keep data somewhere else, set `HELIOS_DATA_DIR` or `paths.data_dir` in the config.
