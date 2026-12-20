# Publishing on GitHub

This repository folder is ready to become its own GitHub repository. Do not include unrelated files from outside this folder, and never commit models, runtime binaries, local data, `.env` files or secrets.

## Pre-publication checklist

1. **Replace placeholders.** `.github/ISSUE_TEMPLATE/config.yml` contains `OWNER/REPOSITORY` in the security advisory URL. Update it to your GitHub user/organization and repository name before or after creating the repository.
2. **Set the code of conduct contact.** `CODE_OF_CONDUCT.md` is the Contributor Covenant 2.1 text fetched from contributor-covenant.org. If it contains a placeholder contact method or you want a specific reporting channel, update the Enforcement section.
3. **Confirm ownership and license.** `LICENSE` is Apache-2.0 for the project's original code and original seed/evaluation documents. Third-party models and datasets keep their licenses ([MODEL_CARD.md](../MODEL_CARD.md), [DATA_SOURCES.md](../DATA_SOURCES.md)).
4. **Run local checks** (all passed on Windows for this release):

   ```bash
   ruff check .
   ruff format --check .
   mypy
   python -m compileall -q core knowledge training terminal monitoring scripts main.py
   python scripts/verify_installation.py --skip-model --skip-runtime
   python -m pytest -q
   HELIOS_RUN_INTEGRATION=1 python -m pytest -q -m integration   # optional, needs real assets
   ```

5. **Check what will be committed.** From this folder:

   ```bash
   git init -b main
   git add .
   git status
   git ls-files --cached | grep -Ei '\.(gguf|safetensors|bin|pt|pth|onnx|db|sqlite|env)$' && echo "STOP: remove large/local files" || true
   ```

   `.gitignore` excludes `.venv/`, `runtime/`, `data/`, `models/*.gguf`, `models/finetuned/`, `datasets/raw/` and similar files. Only small original datasets and metadata should be tracked.

6. **Commit and push** to a new empty repository:

   ```bash
   git commit -m "Initial release: LiMu Helios 2.1"
   git remote add origin https://github.com/<OWNER>/<REPOSITORY>.git
   git push -u origin main
   ```

7. **Add repository metadata:** a description such as "LiMu Helios 2.1 - local AI assistant with a from-scratch PyTorch Transformer (helios_lm), RAG, memory and optional llama.cpp models", topics such as `local-ai`, `llm`, `from-scratch`, `transformer`, `pytorch`, `bpe-tokenizer`, `rag`, `llama-cpp`, `gguf`, `python`, and a link to the docs.
8. **Protect `main`:** require the CI workflow to pass before merge, disallow force pushes, and enable private vulnerability reporting under Security settings.
9. **Optional:** add CI/status badges to `README.md` once the first workflow run succeeds on GitHub.

## Included GitHub files

- `.github/workflows/ci.yml` — matrix: `windows-latest` and `ubuntu-latest`, Python 3.11 and 3.13. Steps: install `requirements-dev.txt`, `ruff check .`, `ruff format --check .`, `mypy`, `python -m compileall`, `scripts/verify_installation.py --skip-model --skip-runtime`, `python -m pytest -q`. No secrets or models are needed. Integration tests are not run in CI because they need multi-gigabyte assets.
- `.github/ISSUE_TEMPLATE/bug_report.yml` — asks for version, OS, Python, hardware/model and sanitized logs.
- `.github/ISSUE_TEMPLATE/feature_request.yml` — scope checks (no paid API requirement; RAG is not training).
- `.github/ISSUE_TEMPLATE/config.yml` — disables blank issues and links to private security reporting (update the placeholder URL).
- `.github/PULL_REQUEST_TEMPLATE.md` — test checklist and honesty checklist.

## What was and was not verified

- The same checks the workflow runs passed locally on Windows 11 with Python 3.13.13: Ruff check, Ruff format check, mypy (42 source files), byte-compile, installation verification and the unit test suite (83 passed; 3 integration tests skipped without real assets).
- The workflow file was **not executed on GitHub Actions** from the development environment. The Ubuntu and Python 3.11/3.12 combinations and remote action versions should be confirmed on the first push. If a runner reports a missing system library for `fastembed`/`onnxruntime`, install it in the workflow rather than disabling tests.

## Repository hygiene

- Never commit `.env`, API keys or tokens. `.env.example` documents optional variables and contains no secrets.
- Never commit `.gguf`, adapter weights, checkpoints, raw corpora or large datasets; use the downloader and import scripts.
- Reports, logs, backups, exports and local databases stay in `data/` and are ignored.
- Keep changelog and version numbers consistent. The current version is **2.1.0** (`core/configuration.py`, `pyproject.toml`, `CHANGELOG.md`).
- Tag releases semantically (`v2.1.0`). Do not attach model weights to releases unless you have verified redistribution rights.

## Suggested GitHub topics

`local-ai`, `llm`, `from-scratch`, `transformer`, `pytorch`, `bpe-tokenizer`, `language-model`, `llama-cpp`, `gguf`, `rag`, `retrieval-augmented-generation`, `sqlite`, `fts5`, `fastembed`, `lora`, `qlora`, `windows`, `offline-ai`, `python`

## Future automation ideas (not implemented)

- Release workflow that builds an sdist/wheel from `pyproject.toml` and validates `pip install --no-deps .`.
- Optional nightly integration job with cached model/runtime assets on a self-hosted or larger runner.
- Documentation link checking.
