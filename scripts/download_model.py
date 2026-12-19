"""Download a registered GGUF model from its official source and verify it.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --model-id qwen2.5-0.5b-instruct-q4_k_m
    python scripts/download_model.py --list
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.configuration import ConfigError, load_config  # noqa: E402
from core.model_manager import ModelError, ModelManager  # noqa: E402

MIB = 1024 * 1024


def _human_size(value: int | float) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download a GGUF model for LiMu Helios 2.1.")
    parser.add_argument("--model-id", default=None, help="Model id from models/registry.json")
    parser.add_argument("--list", action="store_true", help="List registered models and local status")
    parser.add_argument("--all", action="store_true", help="Download every registered model")
    parser.add_argument("--force", action="store_true", help="Download again even if the file exists")
    parser.add_argument("--verify", action="store_true", help="Verify local size without downloading")
    args = parser.parse_args(argv)

    try:
        config = load_config()
        config.ensure_directories()
        manager = ModelManager(config)
    except (ConfigError, ModelError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.list:
        print("Registered models:")
        for status in manager.list_status():
            marker = "*" if status["active"] else " "
            state = (
                "installed" if status["installed"] else ("incomplete file" if status["partial"] else "not installed")
            )
            print(
                f" {marker} {status['id']}  [{state}]  {_human_size(status['expected_size_bytes'])}  "
                f"{status['quantization']}  {status['license']}"
            )
        return 0

    if args.verify:
        targets = (
            [entry["id"] for entry in manager.entries()] if args.all else [args.model_id or manager.active_model_id()]
        )
        ok = True
        for target in targets:
            try:
                valid, message = manager.verify_model(target)
            except ModelError as exc:
                valid, message = False, str(exc)
            print(f"{target}: {'OK' if valid else 'FAILED'} - {message}")
            ok = ok and valid
        return 0 if ok else 1

    targets = [entry["id"] for entry in manager.entries()] if args.all else [args.model_id or manager.active_model_id()]
    last_print = {"time": 0.0}

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if now - last_print["time"] < 1.0 and done != total:
            return
        last_print["time"] = now
        total = total or 0
        percent = (done * 100 / total) if total else 0
        print(f"  {percent:5.1f}%  {_human_size(done)} / {_human_size(total)}", flush=True)

    overall_ok = True
    for target in targets:
        try:
            entry = manager.get_entry(target)
        except ModelError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            overall_ok = False
            continue
        print(f"Model: {entry['name']}")
        print(f"Source: {entry['source_page']}")
        print(f"License: {entry['license']} ({entry.get('license_url', '')})")
        print(f"Target: {manager.local_path(entry)}  ({_human_size(int(entry['size_bytes']))})")
        try:
            path = manager.download_model(target, force=args.force, progress=progress)
        except (ModelError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            overall_ok = False
            continue
        print(f"Verified and ready: {path}")
    if overall_ok:
        print("Next: run.bat  (or: python main.py)")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
