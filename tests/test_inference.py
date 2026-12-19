"""Unit tests for the local llama.cpp backend helpers."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from core.inference import InferenceError, LlamaServerBackend, find_free_port


def _backend(tmp_path: Path, executable: Path, model_path: Path) -> LlamaServerBackend:
    return LlamaServerBackend(
        executable=executable,
        backend="cpu",
        model_path=model_path,
        context_length=1024,
        gpu_layers=0,
        threads=2,
        batch_size=128,
        flash_attention=True,
        preferred_port=find_free_port("127.0.0.1", 39000),
        startup_timeout_seconds=5,
        generation_timeout_seconds=10,
        log_path=tmp_path / "logs" / "server.log",
    )


def test_find_free_port_returns_bindable_port() -> None:
    port = find_free_port("127.0.0.1", 39100)
    assert 1024 <= port <= 65535
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))


def test_missing_executable_raises_clear_error(tmp_path: Path) -> None:
    backend = _backend(tmp_path, tmp_path / "missing-llama-server.exe", tmp_path / "model.gguf")
    try:
        with pytest.raises(InferenceError, match="executable not found"):
            backend.load()
        assert backend.loaded is False
        assert backend.port is None
    finally:
        backend.unload()


def test_missing_model_raises_clear_error(tmp_path: Path) -> None:
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"stub")
    backend = _backend(tmp_path, executable, tmp_path / "missing.gguf")
    try:
        with pytest.raises(InferenceError, match="Model file not found"):
            backend.load()
    finally:
        backend.unload()


def test_chat_without_loaded_model_raises(tmp_path: Path) -> None:
    backend = _backend(tmp_path, tmp_path / "missing", tmp_path / "missing.gguf")
    with pytest.raises(InferenceError, match="not loaded"):
        list(backend.chat_stream([{"role": "user", "content": "hi"}], {}))
    assert backend.health() is False
