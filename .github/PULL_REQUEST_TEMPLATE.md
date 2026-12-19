## What changed

Describe the change and the problem it solves.

## How it was tested

List the exact commands you ran and what you observed. Do not claim tests you did not run.

- [ ] `ruff check .`
- [ ] `ruff format --check .`
- [ ] `mypy`
- [ ] `python -m pytest -q`
- [ ] Integration tests (only if model/runtime assets were available): `HELIOS_RUN_INTEGRATION=1 python -m pytest -q -m integration`

## Checklist

- [ ] I did not add fake model responses, hardcoded benchmark results or unverified claims.
- [ ] RAG changes are not described as model weight changes.
- [ ] No model weights, raw datasets, secrets, `.env` files or private data are included.
- [ ] New external sources or datasets have their license and URL recorded.
- [ ] Documentation is updated when behavior or configuration changes.
- [ ] I did not weaken or skip tests to hide a failure.

## Hardware tested

CPU, RAM, GPU, VRAM, OS, Python version, model id, backend (CPU/CUDA).
