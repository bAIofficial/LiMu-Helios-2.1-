"""Hardware detection and model memory planning."""

from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

MIB = 1024 * 1024


@dataclass
class GpuInfo:
    index: int
    name: str
    vram_total_mb: float
    vram_free_mb: float
    driver_version: str


@dataclass
class HardwareInfo:
    os_name: str
    os_version: str
    python_version: str
    cpu_name: str
    physical_cores: int
    logical_cores: int
    ram_total_mb: float
    ram_available_mb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    nvidia_smi_available: bool = False

    @property
    def has_nvidia_gpu(self) -> bool:
        return bool(self.gpus)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryPlan:
    model_id: str
    backend: str
    gpu_layers: int
    total_layers: int
    weights_mb: float
    kv_cache_mb: float
    overhead_mb: float
    required_ram_mb: float
    required_vram_mb: float
    fits: bool
    runtime_ready: bool = True
    warnings: list[str] = field(default_factory=list)

    @property
    def uses_gpu(self) -> bool:
        return self.backend == "cuda" and self.gpu_layers > 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["uses_gpu"] = self.uses_gpu
        return data


def _run_nvidia_smi() -> tuple[bool, list[GpuInfo]]:
    query = "index,name,memory.total,memory.free,driver_version"
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, []
    if completed.returncode != 0:
        return False, []
    gpus: list[GpuInfo] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(
                GpuInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    vram_total_mb=float(parts[2]),
                    vram_free_mb=float(parts[3]),
                    driver_version=",".join(parts[4:]),
                )
            )
        except ValueError:
            continue
    return bool(gpus), gpus


def _cpu_name() -> str:
    name = platform.processor().strip()
    return name or platform.machine() or "unknown CPU"


def detect_hardware() -> HardwareInfo:
    """Detect real CPU, RAM and NVIDIA GPU resources. No background polling."""
    memory = psutil.virtual_memory()
    nvidia_ok, gpus = _run_nvidia_smi()
    return HardwareInfo(
        os_name=platform.system(),
        os_version=platform.release(),
        python_version=sys.version.split()[0],
        cpu_name=_cpu_name(),
        physical_cores=psutil.cpu_count(logical=False) or 0,
        logical_cores=psutil.cpu_count(logical=True) or 0,
        ram_total_mb=round(memory.total / MIB, 1),
        ram_available_mb=round(memory.available / MIB, 1),
        gpus=gpus,
        nvidia_smi_available=nvidia_ok,
    )


def server_executable_name() -> str:
    return "llama-server.exe" if platform.system() == "Windows" else "llama-server"


def server_directory(runtime_dir: Path, backend: str) -> Path:
    return runtime_dir / "llama" / backend


def server_executable(runtime_dir: Path, backend: str) -> Path:
    return server_directory(runtime_dir, backend) / server_executable_name()


def runtime_available(runtime_dir: Path, backend: str) -> bool:
    return server_executable(runtime_dir, backend).is_file()


def create_memory_plan(
    entry: dict[str, Any],
    *,
    context_length: int,
    hardware: HardwareInfo,
    cuda_runtime_available: bool,
    cpu_runtime_available: bool = True,
    requested_backend: str = "auto",
    requested_gpu_layers: str | int = "auto",
    reserve_vram_mb: float = 256.0,
    reserve_ram_mb: float = 768.0,
) -> MemoryPlan:
    """Estimate RAM/VRAM needs before loading a model.

    The estimate uses the GGUF file size, a per-model KV-cache estimate and a
    fixed runtime overhead. It is deliberately conservative: a model is only
    planned for full GPU offload when the estimate fits in free VRAM.
    """
    warnings: list[str] = []
    weights_mb = float(entry["size_bytes"]) / MIB
    kv_cache_mb = float(entry.get("kv_cache_mb_per_4096_tokens", 128)) * (context_length / 4096.0)
    overhead_mb = float(entry.get("runtime_overhead_mb", 384))
    total_mb = weights_mb + kv_cache_mb + overhead_mb
    total_layers = int(entry.get("layer_count", 28))

    backend = requested_backend
    if backend == "auto":
        if cuda_runtime_available and hardware.gpus:
            backend = "cuda"
        else:
            backend = "cpu"
            if hardware.gpus and not cuda_runtime_available:
                warnings.append("NVIDIA GPU detected, but no CUDA llama.cpp runtime is installed. Using CPU.")
            elif not hardware.gpus:
                warnings.append("No NVIDIA GPU detected. Using CPU.")
    elif backend == "cuda" and (not cuda_runtime_available or not hardware.gpus):
        warnings.append("CUDA was requested but is not available. Falling back to the CPU runtime.")
        backend = "cpu"

    gpu_layers = 0
    if backend == "cuda":
        gpu = hardware.gpus[0]
        usable_vram = max(0.0, gpu.vram_free_mb - reserve_vram_mb)
        if requested_gpu_layers == "auto":
            if usable_vram >= total_mb:
                gpu_layers = total_layers
            else:
                remaining_for_weights = max(0.0, usable_vram - kv_cache_mb - overhead_mb)
                fitted = int((remaining_for_weights / weights_mb) * total_layers) if weights_mb > 0 else 0
                gpu_layers = max(0, min(total_layers - 1, fitted))
                if gpu_layers >= 1:
                    warnings.append(
                        f"Model needs about {total_mb:.0f} MB but only {gpu.vram_free_mb:.0f} MB VRAM is free. "
                        f"Offloading {gpu_layers}/{total_layers} layers to the GPU and keeping the rest in RAM."
                    )
                else:
                    warnings.append(
                        f"Not enough free VRAM ({gpu.vram_free_mb:.0f} MB) for GPU offload. Running on CPU."
                    )
                    backend = "cpu"
        else:
            gpu_layers = max(0, min(total_layers, int(requested_gpu_layers)))
            if gpu_layers == 0:
                backend = "cpu"
                warnings.append("model.gpu_layers is 0. Running on CPU.")
            elif gpu_layers < total_layers:
                warnings.append(f"Explicit partial GPU offload: {gpu_layers}/{total_layers} layers.")

    if backend == "cuda" and gpu_layers > 0:
        gpu = hardware.gpus[0]
        ratio = gpu_layers / total_layers
        required_vram_mb = weights_mb * ratio + kv_cache_mb + overhead_mb
        required_ram_mb = weights_mb * (1.0 - ratio) + overhead_mb + 256.0
        if gpu_layers == total_layers:
            required_ram_mb = 512.0
        if required_vram_mb > gpu.vram_free_mb - 64.0:
            warnings.append(
                f"The planned GPU load needs about {required_vram_mb:.0f} MB VRAM, but only "
                f"{gpu.vram_free_mb:.0f} MB is free. The load may fail; close GPU applications or lower GPU layers."
            )
    else:
        backend = "cpu"
        gpu_layers = 0
        required_vram_mb = 0.0
        required_ram_mb = total_mb

    runtime_ready = cuda_runtime_available if backend == "cuda" else cpu_runtime_available
    if not runtime_ready:
        warnings.append(f"The llama.cpp {backend} runtime is not installed. Run: python scripts/setup_runtime.py")

    usable_ram = hardware.ram_available_mb - reserve_ram_mb
    fits = required_ram_mb <= usable_ram and runtime_ready
    if required_ram_mb > usable_ram:
        warnings.append(
            f"Estimated RAM need is {required_ram_mb:.0f} MB, but only {hardware.ram_available_mb:.0f} MB is "
            f"available ({reserve_ram_mb:.0f} MB is kept free). Close other applications or choose a smaller model."
        )

    return MemoryPlan(
        model_id=str(entry["id"]),
        backend=backend,
        gpu_layers=gpu_layers,
        total_layers=total_layers,
        weights_mb=round(weights_mb, 1),
        kv_cache_mb=round(kv_cache_mb, 1),
        overhead_mb=round(overhead_mb, 1),
        required_ram_mb=round(required_ram_mb, 1),
        required_vram_mb=round(required_vram_mb, 1),
        fits=fits,
        runtime_ready=runtime_ready,
        warnings=warnings,
    )


def choose_threads(logical_cores: int, requested: int | None) -> int:
    """Choose a conservative CPU thread count for llama.cpp."""
    if requested is not None:
        return max(1, int(requested))
    if logical_cores <= 0:
        return 4
    return max(2, min(12, logical_cores - 1))
