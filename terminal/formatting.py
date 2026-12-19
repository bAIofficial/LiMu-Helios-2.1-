"""Terminal formatting helpers."""

from __future__ import annotations

import sys
from typing import TextIO

from rich.console import Console

from core.configuration import VERSION
from knowledge.citations import format_source_lines

BANNER_WIDTH = 52


def make_console(*, color: bool = True, file: TextIO | None = None, width: int | None = None) -> Console:
    return Console(
        file=file or sys.stdout,
        highlight=False,
        markup=True,
        color_system="auto" if color else None,
        width=width,
        soft_wrap=False,
    )


def print_banner(console: Console) -> None:
    console.print("=" * BANNER_WIDTH, style="bold cyan", markup=False)
    console.print(f"{'LiMu Helios ' + VERSION:^{BANNER_WIDTH}}", style="bold cyan", markup=False)
    console.print(f"{'INDEPENDENT LOCAL AI':^{BANNER_WIDTH}}", style="bold cyan", markup=False)
    console.print("=" * BANNER_WIDTH, style="bold cyan", markup=False)


def format_bytes(size: int | float) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def format_mib(value_mb: float) -> str:
    if value_mb >= 1024:
        return f"{value_mb / 1024:.2f} GB"
    return f"{value_mb:.0f} MB"


def format_sources_block(sources: list[dict[str, object]], *, show_preview: bool = False) -> str:
    return "\n".join(format_source_lines(sources, show_preview=show_preview))


def print_sources(console: Console, sources: list[dict[str, object]], *, show_preview: bool = False) -> None:
    if not sources:
        return
    console.print("Sources:", style="bold", markup=False)
    for line in format_source_lines(sources, show_preview=show_preview):
        console.print(line, markup=False, highlight=False, soft_wrap=True)
