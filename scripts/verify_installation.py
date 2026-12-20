"""Verify the LiMu Helios 2.1 installation and initialize local databases.

Usage:
    python scripts/verify_installation.py
    python scripts/verify_installation.py --skip-model --skip-runtime   # CI / minimal install
    python scripts/verify_installation.py --require-model
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a LiMu Helios 2.1 installation.")
    parser.add_argument("--skip-model", action="store_true", help="Do not report a missing model as a problem")
    parser.add_argument("--skip-runtime", action="store_true", help="Do not check llama.cpp binaries")
    parser.add_argument("--require-model", action="store_true", help="Fail if the active model is not installed")
    parser.add_argument(
        "--check-embeddings", action="store_true", help="Load/download the embedding model to verify it"
    )
    args = parser.parse_args(argv)

    failures: list[str] = []
    warnings: list[str] = []

    def ok(message: str) -> None:
        print(f"[ OK ] {message}")

    def warn(message: str) -> None:
        warnings.append(message)
        print(f"[WARN] {message}")

    def fail(message: str) -> None:
        failures.append(message)
        print(f"[FAIL] {message}")

    version = sys.version_info
    if (3, 11) <= (version.major, version.minor) <= (3, 13):
        ok(f"Python {platform.python_version()} ({sys.executable})")
    else:
        fail(f"Python {platform.python_version()} is not supported. Use Python 3.11, 3.12 or 3.13.")

    for module_name in ("httpx", "yaml", "dotenv", "psutil", "rich", "numpy", "fastembed", "pypdf"):
        try:
            module = importlib.import_module(module_name)
            ok(f"Dependency '{module_name}' {getattr(module, '__version__', '')}".rstrip())
        except Exception as exc:
            fail(f"Dependency '{module_name}' cannot be imported: {exc}")

    try:
        from core.configuration import APP_NAME, VERSION, load_config

        config = load_config()
        config.ensure_directories()
        ok(f"{APP_NAME} {VERSION} configuration loaded from {config.config_path}")
    except Exception as exc:
        fail(f"Configuration could not be loaded: {exc}")
        return 1

    from core.hardware import detect_hardware, runtime_available

    try:
        hardware = detect_hardware()
        ok(
            f"Hardware: {hardware.logical_cores} logical CPU cores, "
            f"{hardware.ram_total_mb / 1024:.1f} GB RAM, "
            f"{len(hardware.gpus)} NVIDIA GPU(s)"
        )
        for gpu in hardware.gpus:
            ok(f"GPU {gpu.index}: {gpu.name}, {gpu.vram_total_mb:.0f} MB VRAM, driver {gpu.driver_version}")
        if not hardware.gpus:
            warn("No NVIDIA GPU detected through nvidia-smi. CPU inference will be used.")
    except Exception as exc:
        fail(f"Hardware detection failed: {exc}")
        hardware = None

    helios_runtime = config.helios.runtime == "helios"
    if helios_runtime:
        try:
            importlib.import_module("torch")
            ok("PyTorch is installed for the native Helios runtime")
        except Exception as exc:
            fail(
                f"PyTorch is needed for the native Helios runtime: {exc}. Run: pip install -r requirements-training.txt"
            )

    if not args.skip_runtime:
        if helios_runtime:
            from helios_lm.checkpoint import verify_checkpoint

            checkpoint_dir = Path(config.helios.checkpoint)
            if not checkpoint_dir.is_absolute():
                checkpoint_dir = config.root / checkpoint_dir
            tokenizer_path = Path(config.helios.tokenizer)
            if not tokenizer_path.is_absolute():
                tokenizer_path = config.root / tokenizer_path
            if not checkpoint_dir.is_dir():
                message = (
                    f"Native Helios checkpoint not found: {checkpoint_dir}. "
                    "Train one with python -m helios_lm.train or set helios.checkpoint in config/config.yaml."
                )
                if args.require_model:
                    fail(message)
                else:
                    warn(message)
            else:
                try:
                    verification = verify_checkpoint(checkpoint_dir)
                    if verification["valid"]:
                        ok(
                            f"Native Helios checkpoint: {checkpoint_dir} "
                            f"({verification['actual_parameters']:,} parameters, manifest valid)"
                        )
                    else:
                        fail("Helios checkpoint integrity check failed: " + "; ".join(verification["problems"]))
                except Exception as exc:
                    fail(f"Helios checkpoint check failed: {exc}")
            if tokenizer_path.is_file():
                ok(f"Helios tokenizer: {tokenizer_path}")
            else:
                fail(f"Helios tokenizer not found: {tokenizer_path}")
        else:
            from core.hardware import server_executable as _server_executable

            cpu_ready = runtime_available(config.runtime_dir, "cpu")
            cuda_ready = runtime_available(config.runtime_dir, "cuda")
            if cpu_ready:
                ok(f"llama.cpp CPU runtime: {_server_executable(config.runtime_dir, 'cpu')}")
            else:
                fail("llama.cpp CPU runtime is missing. Run: python scripts/setup_runtime.py")
            if cuda_ready:
                ok(f"llama.cpp CUDA runtime: {_server_executable(config.runtime_dir, 'cuda')}")
            elif hardware and hardware.gpus:
                warn("CUDA runtime is missing; the NVIDIA GPU will not be used. Run: python scripts/setup_runtime.py")
            else:
                ok("CUDA runtime not installed (not needed without an NVIDIA GPU)")
    else:
        print("[SKIP] Runtime check skipped")

    if helios_runtime:
        print("[INFO] Qwen GGUF model registry check skipped: the native Helios runtime is active.")
        manager = None
    else:
        try:
            from core.model_manager import ModelManager

            manager = ModelManager(config, hardware)
            active = manager.active_model_id()
            status = next(item for item in manager.list_status() if item["id"] == active)
            if status["installed"]:
                ok(f"Active model installed: {active} ({status['size_bytes'] / (1024**3):.2f} GB)")
                if not args.skip_model:
                    plan = manager.plan_for(manager.get_entry(active))
                    for message in plan.warnings:
                        warn(message)
                    if plan.fits:
                        ok(
                            f"Model memory plan: backend={plan.backend}, GPU layers={plan.gpu_layers}/{plan.total_layers}, "
                            f"estimated RAM {plan.required_ram_mb:.0f} MB, VRAM {plan.required_vram_mb:.0f} MB"
                        )
                    else:
                        fail("Model memory plan does not fit. " + " ".join(plan.warnings))
            else:
                message = (
                    f"Model '{active}' is not installed yet. Run: python scripts/download_model.py --model-id {active}"
                )
                if args.require_model:
                    fail(message)
                else:
                    warn(message)
        except Exception as exc:
            fail(f"Model registry check failed: {exc}")
            manager = None

    try:
        from core.memory import MemoryStore
        from knowledge.vector_store import KnowledgeStore

        store = KnowledgeStore(config.knowledge_db)
        stats = store.stats()
        store.close()
        ok(
            f"Knowledge database initialized: {stats['documents']} documents, {stats['chunks']} chunks, "
            f"FTS5={'on' if stats['fts_enabled'] else 'off'} ({stats['db_path']})"
        )
    except Exception as exc:
        fail(f"Knowledge database initialization failed: {exc}")
        store = None

    try:
        memory = MemoryStore(config.memory_db)
        memory_stats = memory.stats()
        memory.close()
        ok(
            f"Memory database initialized: {memory_stats['sessions']} sessions, {memory_stats['messages']} messages ({memory_stats['db_path']})"
        )
    except Exception as exc:
        fail(f"Memory database initialization failed: {exc}")

    if args.check_embeddings:
        try:
            from knowledge.embeddings import FastEmbedEmbeddings

            embedder = FastEmbedEmbeddings(
                config.embedding.model,
                config.embedding.cache_dir,
                dimension=config.embedding.dimension,
            )
            vector = embedder.embed_query("installation verification query")
            ok(f"Embedding model ready: {config.embedding.model} (dimension {vector.shape[0]})")
        except Exception as exc:
            fail(f"Embedding model check failed: {exc}")

    missing_training: list[str] = []
    for module_name in ("torch", "transformers", "peft", "datasets", "accelerate"):
        try:
            importlib.import_module(module_name)
        except Exception:
            missing_training.append(module_name)
    if missing_training:
        print(f"[INFO] Optional training packages not installed: {', '.join(missing_training)}. See docs/TRAINING.md.")
    else:
        ok("Optional training packages are installed (torch, transformers, peft, datasets, accelerate)")

    print("")
    if failures:
        print(f"Verification FAILED with {len(failures)} problem(s) and {len(warnings)} warning(s).")
        return 1
    print(f"Verification passed with {len(warnings)} warning(s).")
    if warnings:
        for message in warnings:
            print(f"  - {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
