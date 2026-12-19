"""Model registry, verification, download and resource planning."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.configuration import AppConfig
from core.download import DownloadError, download_file
from core.hardware import (
    HardwareInfo,
    MemoryPlan,
    create_memory_plan,
    detect_hardware,
    runtime_available,
)
from core.logging import get_logger

log = get_logger("models")


class ModelError(RuntimeError):
    """Base error for model management."""


class ModelNotFoundError(ModelError):
    """The requested model id is not in the registry or not installed."""


class ModelDownloadError(ModelError):
    """A model download failed or failed verification."""


class InsufficientResourcesError(ModelError):
    """The model cannot fit in the available RAM/VRAM."""


class ModelManager:
    """Owns model metadata and files. It does not run inference."""

    def __init__(self, config: AppConfig, hardware: HardwareInfo | None = None) -> None:
        self.config = config
        self.hardware = hardware or detect_hardware()
        self._registry = self._load_registry()

    def _load_registry(self) -> dict[str, Any]:
        path = self.config.registry_path
        if not path.is_file():
            raise ModelError(f"Model registry not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelError(f"Cannot read model registry {path}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise ModelError("Model registry must contain a 'models' list.")
        ids: set[str] = set()
        for entry in data["models"]:
            for field in ("id", "name", "filename", "download_url", "size_bytes", "license"):
                if field not in entry:
                    raise ModelError(f"Model registry entry is missing '{field}'.")
            model_id = str(entry["id"])
            if model_id in ids:
                raise ModelError(f"Duplicate model id in registry: {model_id}")
            ids.add(model_id)
            filename = str(entry["filename"])
            if Path(filename).name != filename or not filename.lower().endswith(".gguf"):
                raise ModelError(f"Unsafe model filename in registry: {filename}")
            if not str(entry["download_url"]).lower().startswith("https://"):
                raise ModelError(f"Model download URL must use HTTPS: {model_id}")
        return data

    def entries(self) -> list[dict[str, Any]]:
        return list(self._registry["models"])

    def get_entry(self, model_id: str | None = None) -> dict[str, Any]:
        target = model_id or self.active_model_id()
        for entry in self.entries():
            if entry["id"] == target:
                return entry
        known = ", ".join(entry["id"] for entry in self.entries())
        raise ModelNotFoundError(f"Unknown model id '{target}'. Known models: {known}")

    def active_model_id(self) -> str:
        state = self._read_state()
        candidate = state.get("active_model")
        if isinstance(candidate, str) and any(entry["id"] == candidate for entry in self.entries()):
            return candidate
        return self.config.model.active

    def set_active_model(self, model_id: str) -> None:
        self.get_entry(model_id)
        state = self._read_state()
        state["active_model"] = model_id
        self._write_state(state)

    def _read_state(self) -> dict[str, Any]:
        path = self.config.state_file
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("Ignoring unreadable state file: %s", path)
            return {}
        return data if isinstance(data, dict) else {}

    def _write_state(self, state: dict[str, Any]) -> None:
        path = self.config.state_file
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(temp, path)

    def local_path(self, entry: dict[str, Any]) -> Path:
        return self.config.models_dir / str(entry["filename"])

    def file_status(self, entry: dict[str, Any]) -> dict[str, Any]:
        path = self.local_path(entry)
        exists = path.is_file()
        actual_size = path.stat().st_size if exists else 0
        expected = int(entry["size_bytes"])
        return {
            "id": entry["id"],
            "name": entry["name"],
            "path": str(path),
            "installed": exists and actual_size == expected,
            "partial": exists and actual_size != expected,
            "size_bytes": actual_size if exists else None,
            "expected_size_bytes": expected,
            "active": entry["id"] == self.active_model_id(),
            "parameters_billion": entry.get("parameters_billion"),
            "quantization": entry.get("quantization"),
            "license": entry.get("license"),
        }

    def list_status(self) -> list[dict[str, Any]]:
        return [self.file_status(entry) for entry in self.entries()]

    def installed(self, entry: dict[str, Any]) -> bool:
        status = self.file_status(entry)
        return bool(status["installed"])

    def plan_for(
        self,
        entry: dict[str, Any],
        *,
        context_length: int | None = None,
        backend: str | None = None,
        gpu_layers: str | int | None = None,
    ) -> MemoryPlan:
        runtime_dir = self.config.runtime_dir
        return create_memory_plan(
            entry,
            context_length=context_length or self.config.model.context_length,
            hardware=self.hardware,
            cuda_runtime_available=runtime_available(runtime_dir, "cuda"),
            cpu_runtime_available=runtime_available(runtime_dir, "cpu"),
            requested_backend=backend or self.config.server.backend,
            requested_gpu_layers=self.config.model.gpu_layers if gpu_layers is None else gpu_layers,
        )

    def download_model(
        self,
        model_id: str | None = None,
        *,
        force: bool = False,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        entry = self.get_entry(model_id)
        destination = self.local_path(entry)
        expected_size = int(entry["size_bytes"])
        expected_hash = entry.get("sha256")
        if destination.is_file() and not force:
            size = destination.stat().st_size
            if size == expected_size:
                log.info("Model already installed: %s", destination)
                return destination
            if size < expected_size:
                log.info("Keeping existing incomplete file for replacement: %s", destination)
            else:
                raise ModelDownloadError(
                    f"Existing file has unexpected size ({size} bytes, expected {expected_size}). "
                    f"Use --force to replace it."
                )
        destination.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(destination.parent).free
        if free < expected_size * 1.05:
            raise ModelDownloadError(
                f"Not enough disk space in {destination.parent}: need about "
                f"{expected_size * 1.05 / (1024**3):.2f} GB, {free / (1024**3):.2f} GB free."
            )
        log.info("Downloading %s from %s", model_id, entry["download_url"])
        try:
            download_file(
                str(entry["download_url"]),
                destination,
                expected_size=expected_size,
                expected_sha256=str(expected_hash) if expected_hash else None,
                progress=progress,
            )
        except DownloadError as exc:
            raise ModelDownloadError(str(exc)) from exc
        log.info("Model downloaded and verified: %s", destination)
        return destination

    def verify_model(self, model_id: str | None = None) -> tuple[bool, str]:
        entry = self.get_entry(model_id)
        path = self.local_path(entry)
        if not path.is_file():
            return False, f"Model file is missing: {path}"
        size = path.stat().st_size
        if size != int(entry["size_bytes"]):
            return False, f"Model size mismatch: got {size} bytes, expected {entry['size_bytes']} bytes."
        return True, f"Model file size is valid: {path}"
