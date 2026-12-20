"""Checkpoint saving, loading and integrity verification for Helios models."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from helios_lm.config import ModelConfig
from helios_lm.model import HeliosLM


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, damaged or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_torch_atomic(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def save_checkpoint(
    directory: str | Path,
    *,
    model: HeliosLM,
    config: ModelConfig,
    tokenizer_path: str | Path,
    step: int,
    tokens_seen: int,
    optimizer: torch.optim.Optimizer | None = None,
    training_state: dict[str, Any] | None = None,
    training_args: dict[str, Any] | None = None,
    dataset_manifest: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write model weights, optimizer state, tokenizer and metadata.

    The manifest is written last and contains SHA-256 hashes for every file.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    model_path = target / "model.pt"
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    _save_torch_atomic(state, model_path)

    optimizer_path = target / "optimizer.pt"
    optimizer_payload: dict[str, Any] = {}
    if optimizer is not None:
        optimizer_payload = {"optimizer": optimizer.state_dict(), "step": step}
        _save_torch_atomic(optimizer_payload, optimizer_path)

    state_payload: dict[str, Any] = {
        "step": step,
        "tokens_seen": tokens_seen,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        **(training_state or {}),
    }
    state_path = target / "training_state.pt"
    _save_torch_atomic(state_payload, state_path)

    tokenizer_target = target / "tokenizer.json"
    if Path(tokenizer_path).resolve() != tokenizer_target.resolve():
        shutil.copyfile(tokenizer_path, tokenizer_target)
    config_path = target / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    breakdown = model.parameter_breakdown()
    files = {}
    for name in ("model.pt", "optimizer.pt", "training_state.pt", "tokenizer.json", "config.json"):
        path = target / name
        if path.is_file():
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest = {
        "format": "helios-checkpoint",
        "version": 1,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "step": step,
        "tokens_seen": tokens_seen,
        "model_config": config.to_dict(),
        "actual_parameters": model.num_parameters,
        "trainable_parameters": model.num_trainable_parameters,
        "parameter_breakdown": breakdown,
        "tokenizer": "tokenizer.json",
        "training_args": training_args or {},
        "dataset": {
            key: value
            for key, value in (dataset_manifest or {}).items()
            if key in {"version", "total_tokens", "total_documents", "tokenizer", "source_ids", "updated_at"}
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cuda": torch.cuda.is_available(),
        },
        "files": files,
        "extra": extra or {},
    }
    manifest_path = target / "manifest.json"
    temp = manifest_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temp, manifest_path)
    return manifest


def verify_checkpoint(directory: str | Path) -> dict[str, Any]:
    """Check that all files exist and match the hashes recorded in the manifest."""
    target = Path(directory)
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        raise CheckpointError(f"Checkpoint manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        raise CheckpointError("Checkpoint manifest has no file list.")
    problems: list[str] = []
    checked: dict[str, str] = {}
    for name, info in files.items():
        path = target / name
        if not path.is_file():
            problems.append(f"missing file: {name}")
            continue
        size = path.stat().st_size
        if size != int(info["bytes"]):
            problems.append(f"size mismatch for {name}: {size} != {info['bytes']}")
            continue
        digest = sha256_file(path)
        if digest != info["sha256"]:
            problems.append(f"sha256 mismatch for {name}")
            continue
        checked[name] = digest
    return {
        "checkpoint": str(target),
        "valid": not problems,
        "problems": problems,
        "checked_files": checked,
        "step": manifest.get("step"),
        "actual_parameters": manifest.get("actual_parameters"),
        "tokens_seen": manifest.get("tokens_seen"),
    }


def load_checkpoint(
    directory: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint into a new HeliosLM instance. Raises CheckpointError on damage."""
    target = Path(directory)
    verification = verify_checkpoint(target)
    if not verification["valid"]:
        raise CheckpointError("Checkpoint integrity check failed: " + "; ".join(verification["problems"]))
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(manifest["model_config"])
    model = HeliosLM(config)
    state = torch.load(target / "model.pt", map_location=map_location, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise CheckpointError(f"State dict mismatch. Missing: {list(missing)}; unexpected: {list(unexpected)}")
    model.to(map_location)
    training_state_path = target / "training_state.pt"
    training_state: dict[str, Any] = {}
    if training_state_path.is_file():
        training_state = torch.load(training_state_path, map_location="cpu", weights_only=False)
    optimizer_path = target / "optimizer.pt"
    optimizer_state: dict[str, Any] | None = None
    if optimizer_path.is_file():
        optimizer_state = torch.load(optimizer_path, map_location="cpu", weights_only=False)
    return {
        "model": model,
        "config": config,
        "manifest": manifest,
        "training_state": training_state,
        "optimizer_state": optimizer_state,
        "tokenizer_path": target / "tokenizer.json",
        "directory": target,
    }
