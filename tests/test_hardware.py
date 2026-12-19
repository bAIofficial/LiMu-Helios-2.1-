"""Unit tests for hardware detection and memory planning."""

from __future__ import annotations

import json

import pytest

from core.hardware import MemoryPlan, choose_threads, create_memory_plan, detect_hardware, runtime_available
from core.model_manager import ModelError, ModelManager
from tests.conftest import fake_hardware, make_test_config

MIB = 1024 * 1024


def _entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "test-model",
        "filename": "test-model.gguf",
        "download_url": "https://example.org/test-model.gguf",
        "license": "Apache-2.0",
        "size_bytes": int(1065.6 * MIB),
        "layer_count": 28,
        "kv_cache_mb_per_4096_tokens": 128,
        "runtime_overhead_mb": 384,
    }
    entry.update(overrides)
    return entry


def test_detect_hardware_returns_real_resources() -> None:
    hardware = detect_hardware()
    assert hardware.logical_cores > 0
    assert hardware.physical_cores > 0
    assert hardware.ram_total_mb > 512
    assert hardware.ram_available_mb > 0
    assert hardware.python_version
    assert isinstance(hardware.gpus, list)
    assert hardware.nvidia_smi_available == bool(hardware.gpus)
    for gpu in hardware.gpus:
        assert gpu.vram_total_mb > 0
        assert gpu.name


def test_full_gpu_offload_fits_on_six_gb_rtx_4050() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(vram_free_mb=5900),
        cuda_runtime_available=True,
        cpu_runtime_available=True,
        requested_backend="auto",
        requested_gpu_layers="auto",
    )
    assert plan.backend == "cuda"
    assert plan.gpu_layers == 28
    assert plan.uses_gpu is True
    assert plan.fits is True
    assert plan.required_vram_mb < 2000
    assert plan.required_vram_mb > plan.weights_mb
    assert plan.required_ram_mb == 512.0


def test_partial_gpu_offload_when_vram_is_low_but_ram_is_enough() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(vram_free_mb=1100, ram_available_mb=12000),
        cuda_runtime_available=True,
        requested_backend="auto",
        requested_gpu_layers="auto",
    )
    assert plan.backend == "cuda"
    assert 0 < plan.gpu_layers < 28
    assert plan.fits is True
    assert any("Offloading" in warning for warning in plan.warnings)
    assert plan.required_ram_mb > 512


def test_no_gpu_falls_back_to_cpu_runtime() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(gpu=False, ram_available_mb=12000),
        cuda_runtime_available=True,
        cpu_runtime_available=True,
        requested_backend="auto",
    )
    assert plan.backend == "cpu"
    assert plan.gpu_layers == 0
    assert plan.required_vram_mb == 0
    assert plan.fits is True
    assert any("No NVIDIA GPU" in warning for warning in plan.warnings)


def test_requested_cuda_without_runtime_falls_back_to_cpu() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(),
        cuda_runtime_available=False,
        cpu_runtime_available=True,
        requested_backend="cuda",
    )
    assert plan.backend == "cpu"
    assert plan.gpu_layers == 0
    assert plan.fits is True
    assert any("Falling back" in warning for warning in plan.warnings)


def test_insufficient_ram_marks_plan_unfit_with_warning() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(gpu=False, ram_available_mb=1500),
        cuda_runtime_available=False,
        cpu_runtime_available=True,
        requested_backend="auto",
    )
    assert plan.backend == "cpu"
    assert plan.fits is False
    assert any("Estimated RAM need" in warning for warning in plan.warnings)


def test_missing_runtime_marks_plan_unfit() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(gpu=False),
        cuda_runtime_available=False,
        cpu_runtime_available=False,
        requested_backend="cpu",
    )
    assert plan.runtime_ready is False
    assert plan.fits is False
    assert any("not installed" in warning for warning in plan.warnings)


def test_zero_gpu_layers_forces_cpu_even_with_cuda_runtime() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=4096,
        hardware=fake_hardware(),
        cuda_runtime_available=True,
        cpu_runtime_available=True,
        requested_backend="cuda",
        requested_gpu_layers=0,
    )
    assert plan.backend == "cpu"
    assert plan.gpu_layers == 0
    assert any("gpu_layers is 0" in warning for warning in plan.warnings)


def test_choose_threads_is_bounded() -> None:
    assert choose_threads(16, None) == 12
    assert choose_threads(4, None) == 3
    assert choose_threads(1, None) == 2
    assert choose_threads(16, 6) == 6
    assert choose_threads(0, None) == 4


def test_runtime_available_only_for_existing_files(tmp_path) -> None:
    assert runtime_available(tmp_path, "cpu") is False
    backend_dir = tmp_path / "llama" / "cpu"
    backend_dir.mkdir(parents=True)
    from core.hardware import server_executable_name

    (backend_dir / server_executable_name()).write_bytes(b"stub")
    assert runtime_available(tmp_path, "cpu") is True


def test_model_manager_validates_registry_and_plans(tmp_path) -> None:
    config = make_test_config(tmp_path)
    manager = ModelManager(config, fake_hardware())
    assert len(manager.entries()) >= 2
    entry = manager.get_entry("qwen2.5-1.5b-instruct-q4_k_m")
    assert entry["license"] == "Apache-2.0"
    assert entry["download_url"].startswith("https://huggingface.co/Qwen/")
    assert manager.installed(entry) is False
    assert manager.local_path(entry) == config.models_dir / entry["filename"]
    status = manager.list_status()
    assert all(item["installed"] is False for item in status)


def test_model_manager_rejects_unsafe_registry(tmp_path) -> None:
    config = make_test_config(tmp_path)
    bad_registry = tmp_path / "registry.json"
    bad_registry.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "bad",
                        "name": "Bad",
                        "filename": "../escape.gguf",
                        "download_url": "http://example.org/bad.gguf",
                        "size_bytes": 1,
                        "license": "none",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    config.registry_path = bad_registry
    with pytest.raises(ModelError, match="Unsafe model filename"):
        ModelManager(config, fake_hardware())


def test_memory_plan_serializes() -> None:
    plan = create_memory_plan(
        _entry(),
        context_length=2048,
        hardware=fake_hardware(gpu=False, ram_available_mb=8000),
        cuda_runtime_available=False,
        requested_backend="cpu",
    )
    data = plan.to_dict()
    assert isinstance(data, dict)
    assert data["kv_cache_mb"] < 128
    assert "uses_gpu" in data
    assert isinstance(plan, MemoryPlan)
