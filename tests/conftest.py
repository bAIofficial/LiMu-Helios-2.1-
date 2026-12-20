"""Shared fixtures and test doubles for the LiMu Helios test suite."""

from __future__ import annotations

import os
import sys
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.configuration import PROJECT_ROOT, AppConfig, load_config  # noqa: E402
from core.hardware import GpuInfo, HardwareInfo  # noqa: E402
from core.inference import BackendInfo, GenerationMetrics, InferenceError  # noqa: E402


def make_test_config(
    tmp_path: Path,
    *,
    memory_enabled: bool = True,
    retrieval_enabled: bool = True,
    real_model_assets: bool = False,
) -> AppConfig:
    """Load the real config, then redirect all writable paths into tmp_path."""
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=PROJECT_ROOT, use_env=False)
    data_dir = tmp_path / "data"
    config.data_dir = data_dir
    config.models_dir = (PROJECT_ROOT / "models") if real_model_assets else (tmp_path / "models")
    config.runtime_dir = (PROJECT_ROOT / "runtime") if real_model_assets else (tmp_path / "runtime")
    config.datasets_dir = PROJECT_ROOT / "datasets"
    config.registry_path = PROJECT_ROOT / "models" / "registry.json"
    config.memory_db = data_dir / "helios.db"
    config.knowledge_db = data_dir / "knowledge.db"
    config.state_file = data_dir / "state.json"
    config.logs_dir = data_dir / "logs"
    config.backups_dir = data_dir / "backups"
    config.exports_dir = data_dir / "exports"
    config.reports_dir = data_dir / "reports"
    config.training_output_dir = tmp_path / "finetuned"
    config.user_overrides_path = tmp_path / "user.yaml"
    config.logging.file = config.logs_dir / "helios.log"
    config.embedding.cache_dir = data_dir / "models" / "embeddings"
    config.memory.enabled = memory_enabled
    config.retrieval.enabled = retrieval_enabled
    config.generation.max_tokens = 64
    config.server.startup_timeout_seconds = 180 if real_model_assets else 5
    config.server.generation_timeout_seconds = 180 if real_model_assets else 30
    config.developer_mode = False
    # The existing engine/terminal tests exercise the Qwen GGUF llama.cpp path.
    # The native Helios runtime has its own tests in test_helios_lm.py.
    config.helios.runtime = "llama"
    config.ui.color = False
    config.ui.stream = True
    config.internet.enabled = False
    config.ensure_directories()
    return config


class ToyEmbeddings:
    """Deterministic test double. Production uses FastEmbedEmbeddings, never this class."""

    model_name = "toy-test-embeddings"
    dimension = 8
    _TOPICS = [
        ("photosynthesis", "plant", "carbon", "oxygen", "chlorophyll"),
        ("python", "guido", "programming", "language", "indentation"),
        ("roman", "rome", "republic", "consul", "senate"),
        ("sqlite", "fts5", "database", "keyword", "index"),
        ("tcp", "ip", "network", "protocol", "packet"),
        ("moon", "ganymede", "jupiter", "planet", "orbit"),
        ("rag", "retrieval", "finetuning", "adapter", "context"),
        ("commit", "git", "repository", "branch", "merge"),
    ]

    def _vector(self, text: str) -> np.ndarray:
        lowered = text.lower()
        values = np.zeros(self.dimension, dtype=np.float32)
        for index, words in enumerate(self._TOPICS):
            values[index] = float(sum(lowered.count(word) for word in words))
        if not np.any(values):
            for token in lowered.split():
                # zlib.crc32 is stable across processes, unlike the built-in hash().
                values[zlib.crc32(token.encode("utf-8")) % self.dimension] += 1.0
        norm = float(np.linalg.norm(values))
        return values / norm if norm > 0 else np.ones(self.dimension, dtype=np.float32) / np.sqrt(self.dimension)

    def embed_passages(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)

    def warm_up(self) -> None:
        """Test double needs no model download."""
        return None


def fake_hardware(
    *,
    gpu: bool = True,
    ram_available_mb: float = 12000.0,
    vram_free_mb: float = 5900.0,
) -> HardwareInfo:
    gpus = [GpuInfo(0, "Test GPU", 6144.0, vram_free_mb, "999.0")] if gpu else []
    return HardwareInfo(
        os_name="TestOS",
        os_version="1.0",
        python_version="3.13.0",
        cpu_name="Test CPU",
        physical_cores=8,
        logical_cores=16,
        ram_total_mb=16384.0,
        ram_available_mb=ram_available_mb,
        gpus=gpus,
        nvidia_smi_available=gpu,
    )


class FakeBackend:
    """In-memory streaming backend for unit tests. It does not run a model."""

    def __init__(
        self,
        reply_parts: Sequence[str] | None = None,
        *,
        backend: str = "cpu",
        port: int = 8090,
        fail: bool = False,
        load_seconds: float = 0.25,
    ) -> None:
        self.reply_parts = list(reply_parts or ["Helios ", "is ", "local."])
        self.backend = backend
        self.port = port
        self.fail = fail
        self.load_seconds = load_seconds
        self._loaded = True
        self.calls: list[dict[str, Any]] = []
        self.last_metrics = GenerationMetrics()

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def chat_stream(self, messages: list[dict[str, str]], params: dict[str, Any]):
        self.calls.append({"messages": [dict(message) for message in messages], "params": dict(params)})
        if self.fail:
            raise InferenceError("simulated inference failure")
        started = time.perf_counter()
        first_token: float | None = None
        for index, piece in enumerate(self.reply_parts):
            if index == 0:
                first_token = time.perf_counter() - started
            yield piece
        elapsed = max(time.perf_counter() - started, 1e-6)
        count = len(self.reply_parts)
        self.last_metrics = GenerationMetrics(
            prompt_tokens=42,
            completion_tokens=count,
            seconds=elapsed,
            tokens_per_second=count / elapsed,
            token_source="chunks",
            first_token_seconds=round(first_token, 4) if first_token is not None else None,
        )

    def info(self) -> BackendInfo:
        return BackendInfo(
            loaded=self.loaded,
            backend=self.backend,
            executable="fake-llama-server",
            model_path="fake-model.gguf",
            port=self.port,
            context_length=4096 if self.loaded else None,
            gpu_layers_requested=0,
            gpu_layers_loaded=0,
            gpu_layers_total=0 if self.backend == "cpu" else 29,
            gpu_model_buffer_mb=None,
            load_seconds=self.load_seconds,
        )


def attach_fake_backend(engine: Any, backend: FakeBackend | None = None, model_id: str = "fake-model") -> FakeBackend:
    fake = backend or FakeBackend()
    engine.backend = fake
    engine.current_model_id = model_id
    try:
        engine.current_plan = engine.models.plan_for(
            engine.models.get_entry(engine.models.active_model_id()), backend="cpu", gpu_layers=0
        )
    except Exception:
        engine.current_plan = None
    engine.model_error = None
    engine.performance.record_model_load(fake.load_seconds)
    return fake


@pytest.fixture
def test_config_factory(tmp_path: Path):
    def _factory(**kwargs: Any) -> AppConfig:
        return make_test_config(tmp_path, **kwargs)

    return _factory


def integration_enabled() -> bool:
    return os.environ.get("HELIOS_RUN_INTEGRATION") == "1"
