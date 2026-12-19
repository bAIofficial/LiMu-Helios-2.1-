#!/usr/bin/env python3
"""LiMu Helios 2.1 entry point.

Run:
    python main.py
"""

from __future__ import annotations

import argparse
import sys

from core.configuration import VERSION


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="helios",
        description="LiMu Helios 2.1 - independent local AI. Launch without arguments for the terminal interface.",
    )
    parser.add_argument("--version", action="store_true", help="Print the version and exit.")
    parser.add_argument("--config", default=None, help="Path to an alternate YAML configuration file.")
    args = parser.parse_args(argv)
    if args.version:
        print(f"LiMu Helios {VERSION}")
        return 0
    from terminal.interface import run_cli

    return run_cli(args.config)


if __name__ == "__main__":
    sys.exit(main())
