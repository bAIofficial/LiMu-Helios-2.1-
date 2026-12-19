"""End-to-end smoke test: load the real model, stream one reply, print metrics.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --prompt "Say hello in one sentence." --max-tokens 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.configuration import ConfigError, load_config  # noqa: E402
from core.engine import HeliosEngine  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load the active model and stream one real reply.")
    parser.add_argument("--prompt", default="Reply in one short sentence: is local inference working?")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--quiet", action="store_true", help="Print only final metrics and status")
    args = parser.parse_args(argv)

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    config.generation.max_tokens = args.max_tokens
    config.retrieval.enabled = False
    engine = HeliosEngine(config)
    try:
        if not engine.initialize(load_model=True):
            print(f"MODEL LOAD FAILED: {engine.model_error}", file=sys.stderr)
            return 1
        print("MODEL LOADED:", engine.active_model_id)
        if engine.backend is not None:
            info = engine.backend.info()
            print(
                f"BACKEND: {info.backend}; requested_gpu_layers={info.gpu_layers_requested}; "
                f"server_reported_gpu_layers={info.gpu_layers_loaded}; "
                f"cuda_model_buffer_mb={info.gpu_model_buffer_mb}; load_seconds={info.load_seconds:.2f}"
            )
        for warning in engine.load_warnings:
            print("WARNING:", warning)
        pieces: list[str] = []
        for event in engine.chat_stream(args.prompt):
            if event.kind == "token":
                pieces.append(event.token)
                if not args.quiet:
                    print(event.token, end="", flush=True)
        if not args.quiet:
            print()
        result = engine.last_result
        if result is None:
            print("No result returned.", file=sys.stderr)
            return 1
        print(f"RESPONSE_CHARS: {len(result.text)}")
        print(
            f"GENERATION: {result.metrics.completion_tokens} tokens ({result.metrics.token_source}) "
            f"in {result.metrics.seconds:.2f} s = {result.metrics.tokens_per_second:.2f} tok/s; "
            f"prompt_tokens={result.metrics.prompt_tokens}"
        )
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
