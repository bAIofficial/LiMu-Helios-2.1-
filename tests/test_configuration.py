"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.configuration import PROJECT_ROOT, ConfigError, load_config


def _write_variant(tmp_path: Path, old: str, new: str) -> Path:
    text = (PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
    assert old in text
    target = tmp_path / "config.yaml"
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    return target


def test_load_default_configuration() -> None:
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=PROJECT_ROOT, use_env=False)
    assert config.model.active == "qwen2.5-1.5b-instruct-q4_k_m"
    assert config.model.context_length == 4096
    assert config.model.gpu_layers == "auto"
    assert config.server.host == "127.0.0.1"
    assert config.server.backend == "auto"
    assert config.internet.enabled is False
    assert config.memory.enabled is True
    assert config.retrieval.semantic_weight + config.retrieval.keyword_weight == pytest.approx(1.0)
    assert config.embedding.model == "BAAI/bge-small-en-v1.5"
    assert config.registry_path == PROJECT_ROOT / "models" / "registry.json"


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HELIOS_PORT", "9123")
    monkeypatch.setenv("HELIOS_INTERNET_ENABLED", "true")
    monkeypatch.setenv("HELIOS_THREADS", "6")
    monkeypatch.setenv("HELIOS_LOG_LEVEL", "debug")
    monkeypatch.setenv("HELIOS_DATA_DIR", str(tmp_path / "custom-data"))
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=PROJECT_ROOT, use_env=False)
    assert config.server.port == 9123
    assert config.internet.enabled is True
    assert config.model.threads == 6
    assert config.logging.level == "DEBUG"
    assert config.data_dir == tmp_path / "custom-data"
    assert config.memory_db == tmp_path / "custom-data" / "helios.db"


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml", root=PROJECT_ROOT, use_env=False)


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(bad, root=PROJECT_ROOT, use_env=False)


def test_non_loopback_server_host_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, "host: 127.0.0.1", "host: 0.0.0.0")
    with pytest.raises(ConfigError, match="loopback"):
        load_config(path, root=PROJECT_ROOT, use_env=False)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("context_length: 4096", "context_length: 100", "context_length"),
        ("temperature: 0.7", "temperature: 5.0", "temperature"),
        ("semantic_weight: 0.65", "semantic_weight: -1", "non-negative"),
        ("chunk_overlap: 150", "chunk_overlap: 900", "chunk_overlap"),
        ("backend: auto", "backend: remote", "server.backend"),
        ("enabled: false", "enabled: maybe", "internet.enabled"),
    ],
)
def test_invalid_settings_are_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = _write_variant(tmp_path, old, new)
    with pytest.raises(ConfigError, match=message):
        load_config(path, root=PROJECT_ROOT, use_env=False)
