# Contributing to LiMu Helios 2.1

Thank you for considering a contribution. The project values honest engineering, reproducible results and local-first privacy over feature count.

## Ground rules

1. **No fake AI functionality.** Do not add hardcoded answers, simulated reasoning or mock benchmarks presented as real.
2. **Be precise about what happened.** Never claim training, evaluation or test runs that did not occur. Report the environment and commands you used.
3. **RAG is not training.** Importing documents must never be described as changing model weights.
4. **No invented results, dates or sources.** Missing metadata stays empty.
5. **Respect licenses and privacy.** Record source URLs and licenses for datasets; do not commit datasets you cannot redistribute; no secrets, `.env` files, personal data, model weights or raw corpora.
6. **Do not weaken checks.** Do not skip or delete tests to hide failures. Integration tests that need large assets may be skipped only through the existing opt-in mechanism.
7. **Do not overwrite unrelated work.** Keep changes scoped to the issue or feature.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python scripts/setup_runtime.py                 # optional for unit tests; needed for real inference
python scripts/download_model.py                # optional; needed for real inference
python scripts/import_sources.py --source-id helios_seed   # seeds DB and embedding cache
```

Optional training work: `pip install -r requirements-training.txt` (CPU PyTorch on Windows; CUDA users install CUDA torch first).

## Checks before a pull request

```bash
ruff check .
ruff format --check .
mypy
python -m compileall -q core knowledge training terminal monitoring scripts main.py
python -m pytest -q
# Optional real-asset tests:
HELIOS_RUN_INTEGRATION=1 python -m pytest -q -m integration
```

Fix the root cause of a failure rather than altering assertions or disabling tests. If a check is genuinely environment-dependent, say which check you could not run and why.

## Code style

- Python 3.11+ syntax, `from __future__ import annotations`, full type annotations on public functions.
- Line length 120, Ruff rules `E,F,I,UP,B` and Ruff formatting (run `ruff format .`).
- Keep modules cohesive: `core` orchestrates and manages models/hardware/memory, `knowledge` handles documents and retrieval, `training` is separate from inference, `terminal` only presents and dispatches.
- User-facing errors must be readable and specific; expected failures should not produce tracebacks in the terminal.
- No silent exception handling in user-facing paths. Log background failures.
- Use parameterized SQL, validate external input, and treat imported documents and URLs as untrusted.
- Tests: use `make_test_config(tmp_path)` and doubles (`ToyEmbeddings`, `FakeBackend`) for unit tests; use `@pytest.mark.integration` plus the existing opt-in skip for tests needing real model/runtime assets. Never require network access in unit tests.

## Adding a model

Add an entry to `models/registry.json` with a permissively licensed, officially sourced GGUF file: id, name, family/version, parameter count, quantization, license and license URL, repository, filename, download URL, byte size, SHA-256, native/recommended context, layer count and memory-plan inputs. Update `MODEL_CARD.md` and tests if behavior depends on it. Never commit the weights.

## Adding a knowledge source

- Local documents/folders and public URLs already work through the existing loader and ingestion.
- For recurring sources, add an entry to `datasets/sources.json` with id, name, type, URL, license, license_url, category, description and item caps. Document it in `DATA_SOURCES.md`.
- New source types need parser, size limits, timeout, URL-safety checks and unit tests for parsing and failure handling.
- Do not scrape sites in ways that violate terms, robots policies or rate limits.

## Adding a training feature

Keep the distinction between adapter SFT and pretraining clear. Validate new config options in `load_training_config`, record actual values in `training_manifest.json`, and update `docs/TRAINING.md`. If a feature needs CUDA/bitsandbytes, document the hardware and do not fake a fallback.

## Commit and pull request

- Use clear commit messages describing why the change exists.
- Keep pull requests focused; update docs and changelog for user-visible changes.
- Fill in the pull request template, including hardware tested and exact commands run.

## Reporting bugs and security issues

- Bugs and feature requests: use the GitHub issue templates. Include version, OS, Python, hardware, active model, command, expected vs actual result and sanitized logs.
- Security problems: follow [SECURITY.md](SECURITY.md), not a public issue.
- Community behavior is covered by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

By contributing, you agree that your contributions are licensed under the Apache License 2.0 (`LICENSE`).
