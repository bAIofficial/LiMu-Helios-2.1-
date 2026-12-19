"""Lightweight on-demand system monitoring using real OS metrics."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

MIB = 1024 * 1024


@dataclass
class SystemSnapshot:
    timestamp: str
    cpu_percent: float
    ram_used_mb: float
    ram_total_mb: float
    gpu_name: str | None = None
    gpu_util_percent: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gpu_snapshot() -> tuple[str | None, float | None, float | None, float | None]:
    query = "name,utilization.gpu,memory.used,memory.total"
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None, None, None
    if completed.returncode != 0:
        return None, None, None, None
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            return parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue
    return None, None, None, None


def collect_system_snapshot(*, include_gpu: bool = True, cpu_interval: float = 0.1) -> SystemSnapshot:
    """Collect one snapshot. Nothing runs in the background between calls."""
    memory = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=cpu_interval)
    gpu_name, gpu_util, vram_used, vram_total = _gpu_snapshot() if include_gpu else (None, None, None, None)
    return SystemSnapshot(
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        cpu_percent=round(cpu, 1),
        ram_used_mb=round(memory.used / MIB, 1),
        ram_total_mb=round(memory.total / MIB, 1),
        gpu_name=gpu_name,
        gpu_util_percent=gpu_util,
        vram_used_mb=vram_used,
        vram_total_mb=vram_total,
    )


def directory_size_bytes(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total
