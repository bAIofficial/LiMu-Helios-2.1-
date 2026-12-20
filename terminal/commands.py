"""Functional slash-command dispatcher for the Helios terminal."""

from __future__ import annotations

import platform
import re
import shlex
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console

from core.coding import CodeAssistant, CodeRunResult, CodingError, language_for_path, runner_available
from core.configuration import APP_NAME, TAGLINE, VERSION
from core.engine import EngineError, HeliosEngine, ModelNotLoadedError
from core.inference import InferenceError
from core.memory import MemoryError
from core.model_manager import ModelError
from core.profiles import PROFILE_ORDER, PROFILES, get_profile, profile_settings
from knowledge.recent import UpdateError
from knowledge.source_manager import SourceError
from monitoring.system_stats import collect_system_snapshot
from terminal.formatting import format_bytes, format_mib, print_sources

COMMAND_HELP: dict[str, str] = {
    "/help": "Show this command reference.",
    "/info": "Show application, model, hardware and storage status.",
    "/stats": "Show real CPU, RAM, GPU, speed, context and database metrics.",
    "/model": "Show the current model.",
    "/model list": "List registered models and whether they are installed.",
    "/model switch <id>": "Load another installed model at runtime.",
    "/model info [id]": "Show registry details and the memory plan for a model.",
    "/sources": "Show sources from the last answer.",
    "/knowledge stats": "Show knowledge database statistics.",
    "/knowledge search <query>": "Search local knowledge (semantic + keyword).",
    "/knowledge import <path|url>": "Import a file, folder or (if enabled) a URL.",
    "/knowledge update [source]": "Fetch new items from enabled online sources (internet must be enabled).",
    "/memory": "Show conversation memory status.",
    "/memory clear [--all]": "Clear the current session, or all sessions with --all.",
    "/memory search <query>": "Search stored messages.",
    "/memory sessions": "List saved sessions. /memory new [title], /memory switch <id>.",
    "/memory pref list|set|get|delete": "Manage local persistent preferences.",
    "/memory export [path]": "Export the current session (add --format json for JSON).",
    "/memory import <path>": "Import a conversation JSON export as a new session.",
    "/history": "Show the current session conversation.",
    "/clear": "Clear the visible terminal only. Memory is not changed.",
    "/settings": "Show the active configuration values.",
    "/benchmark": "Run real generation and retrieval measurements.",
    "/evaluate [retrieval|generation [limit]]": "Run reproducible local evaluations.",
    "/debug [on|off|export [path]]": "Inspect developer diagnostics or export a report.",
    "/export [path]": "Export the current conversation (Markdown by default).",
    "/backup": "Create a verified backup of the memory database.",
    "/restore <path>": "Restore memory from a backup (asks for confirmation).",
    "/version": "Show version and platform information.",
    "/menu": "Return to the main menu.",
    "/profile": "Show the active performance profile.",
    "/profile low|efficient|max": "Switch profile (Low, Efficient, Max) and reload the model.",
    "/code <task>": "Write code, save it in data/code and offer to run it.",
    "/code list": "List saved code files in data/code.",
    "/code run <file>": "Run a saved Python or JavaScript file.",
    "/exit": "Unload the model and leave Helios.",
}


@dataclass
class CommandOutcome:
    handled: bool
    should_exit: bool = False
    return_to_menu: bool = False


def _flatten(data: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            items.extend(_flatten(value, name))
        else:
            items.append((name, value))
    return items


def _resolve_with_fallback(raw: str, primary: Path, fallback: Path | None = None) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    candidate = primary / path
    if candidate.exists() or fallback is None:
        return candidate
    other = fallback / path
    return other if other.exists() else candidate


class CommandDispatcher:
    def __init__(
        self,
        engine: HeliosEngine,
        console: Console,
        input_func: Callable[[str], str] = input,
    ) -> None:
        self.engine = engine
        self.console = console
        self.input_func = input_func

    # ----------------------------------------------------------------- output
    def _out(self, text: str = "", *, style: str | None = None) -> None:
        self.console.print(text, style=style, markup=False, highlight=False, soft_wrap=True)

    def _error(self, text: str) -> None:
        self._out(f"Error: {text}", style="bold red")

    def _warn(self, text: str) -> None:
        self._out(f"Warning: {text}", style="yellow")

    def _heading(self, text: str) -> None:
        self._out(text, style="bold cyan")

    @staticmethod
    def _split(args: str) -> list[str]:
        try:
            return shlex.split(args, posix=True)
        except ValueError as exc:
            raise EngineError(f"Cannot parse arguments: {exc}") from exc

    # --------------------------------------------------------------- dispatch
    def run(self, line: str) -> CommandOutcome:
        parts = line.strip().split(maxsplit=1)
        command = parts[0].lower()
        args = parts[1].strip() if len(parts) > 1 else ""
        try:
            if command == "/help":
                self._help()
            elif command == "/info":
                self._info()
            elif command == "/stats":
                self._stats()
            elif command == "/model":
                self._model(args)
            elif command == "/sources":
                self._sources()
            elif command == "/knowledge":
                self._knowledge(args)
            elif command == "/memory":
                self._memory(args)
            elif command == "/history":
                self._history()
            elif command == "/clear":
                if self.console.is_terminal:
                    self.console.clear()
                else:
                    self._out("Screen clear is only available in an interactive terminal. Memory was not changed.")
            elif command == "/settings":
                self._settings()
            elif command == "/profile":
                self._profile(args)
            elif command == "/code":
                self._code(args)
            elif command == "/menu":
                self._out("Returning to the main menu.")
                return CommandOutcome(handled=True, return_to_menu=True)
            elif command == "/benchmark":
                self._benchmark()
            elif command == "/evaluate":
                self._evaluate(args)
            elif command == "/debug":
                self._debug(args)
            elif command == "/export":
                self._export(args)
            elif command == "/backup":
                self._backup()
            elif command == "/restore":
                return self._restore(args)
            elif command == "/version":
                self._version()
            elif command == "/exit":
                self._out("Stopping Helios. Model unloaded; local data stays on this computer.")
                return CommandOutcome(handled=True, should_exit=True)
            else:
                self._error(f"Unknown command: {command}. Type /help for the command list.")
        except ModelNotLoadedError as exc:
            self._error(str(exc))
        except (
            EngineError,
            InferenceError,
            CodingError,
            MemoryError,
            ModelError,
            UpdateError,
            SourceError,
            ValueError,
        ) as exc:
            self._error(str(exc))
        except KeyboardInterrupt:
            self._out("\nCommand cancelled.")
        except Exception as exc:  # keep the terminal alive on unexpected command errors
            self._error(f"Unexpected failure in {command}: {exc}")
        return CommandOutcome(handled=True)

    # ------------------------------------------------------------------- help
    def _help(self) -> None:
        self._heading("LiMu Helios 2.1 - command reference")
        self._out("Type a normal message and press Enter to chat. Use Ctrl+C to cancel a reply.")
        self._out("")
        for command, description in COMMAND_HELP.items():
            if command in {
                "/model list",
                "/model switch <id>",
                "/model info [id]",
                "/memory clear [--all]",
                "/memory search <query>",
                "/memory sessions",
                "/memory pref list|set|get|delete",
                "/memory export [path]",
                "/memory import <path>",
                "/knowledge stats",
                "/knowledge search <query>",
                "/knowledge import <path|url>",
                "/knowledge update [source]",
                "/evaluate [retrieval|generation [limit]]",
                "/debug [on|off|export [path]]",
                "/profile low|efficient|max",
                "/code list",
                "/code run <file>",
            }:
                continue
            self._out(f"  {command:<22} {description}")
        self._out("")
        self._heading("Subcommands")
        for command in ("/model", "/knowledge", "/memory", "/evaluate", "/debug", "/profile", "/code"):
            for sub, description in COMMAND_HELP.items():
                if sub.startswith(command + " "):
                    self._out(f"  {sub:<38} {description}")

    # ------------------------------------------------------------------- info
    def _info(self) -> None:
        engine = self.engine
        self._heading(f"{APP_NAME} {VERSION}")
        self._out(TAGLINE)
        self._out("")
        self._out(f"Active model id : {engine.active_model_id}")
        self._out(f"Model loaded    : {'yes' if engine.model_loaded else 'no'}")
        if engine.model_loaded and engine.backend is not None:
            info = engine.backend.info()
            if info.executable and "helios_lm" in info.executable:
                self._out(
                    f"Backend         : native Helios from scratch on {info.backend.upper()} "
                    f"(PyTorch, checkpoint {info.model_path})"
                )
            elif info.backend == "cuda":
                self._out(
                    f"Backend         : CUDA llama.cpp on 127.0.0.1:{info.port} "
                    f"(server log: {info.gpu_layers_loaded}/{info.gpu_layers_total} layers on GPU)"
                )
            else:
                self._out(f"Backend         : CPU llama.cpp on 127.0.0.1:{info.port}")
        elif engine.model_error:
            self._warn(engine.model_error)
        context_tokens = (
            engine.backend.info().context_length
            if engine.model_loaded and engine.backend is not None
            else engine.config.model.context_length
        )
        self._out(f"Context length  : {context_tokens} tokens")
        hardware = engine.hardware
        gpu_text = (
            "; ".join(
                f"{gpu.name} ({format_mib(gpu.vram_free_mb)} free / {format_mib(gpu.vram_total_mb)} total)"
                for gpu in hardware.gpus
            )
            if hardware.gpus
            else "no NVIDIA GPU detected"
        )
        self._out(
            f"Hardware        : {hardware.logical_cores} logical CPU cores; {format_mib(hardware.ram_available_mb)} RAM free of {format_mib(hardware.ram_total_mb)}"
        )
        self._out(f"GPU             : {gpu_text}")
        if engine.memory_store is not None:
            stats = engine.memory_store.stats()
            self._out(
                f"Memory          : persistent SQLite, session {engine.session_id}, {stats['messages']} message(s), {stats['sessions']} session(s)"
            )
        else:
            self._out(
                f"Memory          : persistent memory disabled ({len(engine._ephemeral_history)} ephemeral message(s))"
            )
        kstats = engine.knowledge_store.stats()
        self._out(
            f"Knowledge       : {kstats['documents']} document(s), {kstats['chunks']} chunk(s), {format_bytes(kstats['db_size_bytes'])}"
        )
        self._out(f"Internet updates: {'enabled' if engine.config.internet.enabled else 'disabled (offline mode)'}")
        self._out(f"Embedding model : {engine.config.embedding.model} (local ONNX)")
        self._out(f"Data directory  : {engine.config.data_dir}")

    # ------------------------------------------------------------------ stats
    def _stats(self) -> None:
        engine = self.engine
        snapshot = collect_system_snapshot(include_gpu=True)
        perf = engine.performance.snapshot()
        kstats = engine.knowledge_store.stats()
        self._heading("Runtime statistics (live measurements)")
        self._out(f"CPU usage        : {snapshot.cpu_percent:.1f}%")
        self._out(
            f"RAM usage        : {format_mib(snapshot.ram_used_mb)} / {format_mib(snapshot.ram_total_mb)} ({snapshot.ram_used_mb * 100 / snapshot.ram_total_mb:.1f}%)"
        )
        if snapshot.gpu_name:
            self._out(
                f"GPU              : {snapshot.gpu_name}, utilization {snapshot.gpu_util_percent:.0f}%, VRAM {snapshot.vram_used_mb:.0f} / {snapshot.vram_total_mb:.0f} MB used"
            )
        else:
            self._out("GPU              : not detected (nvidia-smi unavailable or no NVIDIA GPU)")
        load_seconds = perf["model_load_seconds"]
        self._out(
            f"Model load time  : {f'{load_seconds:.2f} s' if load_seconds is not None else 'not recorded in this process'}"
        )
        last = perf["last_generation"]
        if last:
            self._out(
                f"Last generation  : {last['completion_tokens']} tokens in {last['seconds']:.2f} s = "
                f"{last['tokens_per_second']:.1f} tok/s ({last['token_source']})"
            )
            if last["prompt_tokens"]:
                context_tokens = last["prompt_tokens"] + last["completion_tokens"]
                self._out(
                    f"Context usage    : ~{context_tokens} / {engine.config.model.context_length} tokens "
                    f"({context_tokens * 100 / engine.config.model.context_length:.1f}%), {last['context_chars']} retrieved context chars"
                )
            else:
                self._out("Context usage    : prompt token count not reported by the server")
        else:
            self._out("Last generation  : no generation recorded yet in this process")
        retrieval = perf["last_retrieval_seconds"]
        self._out(
            f"Retrieval latency: {f'{retrieval:.3f} s' if retrieval is not None else 'no retrieval recorded yet'}"
        )
        self._out(
            f"Knowledge DB     : {format_bytes(kstats['db_size_bytes'])} ({kstats['documents']} documents, {kstats['chunks']} chunks)"
        )
        if engine.memory_store is not None:
            mstats = engine.memory_store.stats()
            self._out(
                f"Memory DB        : {format_bytes(mstats['db_size_bytes'])} ({mstats['sessions']} sessions, {mstats['messages']} messages)"
            )
        else:
            self._out("Memory DB        : disabled")

    # ------------------------------------------------------------------ model
    def _model(self, args: str) -> None:
        engine = self.engine
        tokens = self._split(args)
        sub = tokens[0].lower() if tokens else ""
        if not sub:
            entry = engine.models.get_entry()
            self._out(f"Active model: {entry['name']} ({entry['id']})")
            self._out(f"Loaded: {'yes' if engine.model_loaded else 'no'}")
            if engine.model_error:
                self._warn(engine.model_error)
            if engine.model_loaded and engine.backend is not None:
                info = engine.backend.info()
                self._out(
                    f"Backend: {info.backend}; GPU layers requested: {info.gpu_layers_requested}; "
                    f"server log: {info.gpu_layers_loaded}/{info.gpu_layers_total} layers on GPU"
                )
                load_text = info.load_seconds if info.load_seconds is not None else "not recorded"
                self._out(
                    f"Port: 127.0.0.1:{info.port}; context: {info.context_length} tokens; load time: {load_text} s"
                    if isinstance(load_text, float)
                    else f"Port: 127.0.0.1:{info.port}; context: {info.context_length} tokens; load time: not recorded"
                )
            elif engine.current_plan is not None:
                self._out(
                    f"Last plan: backend={engine.current_plan.backend}, GPU layers={engine.current_plan.gpu_layers}/{engine.current_plan.total_layers}"
                )
            self._out("Use /model list, /model switch <id>, or /model info [id].")
            return
        if sub == "list":
            self._heading("Registered models")
            for status in engine.models.list_status():
                active = "*" if status["active"] else " "
                state = (
                    "installed"
                    if status["installed"]
                    else ("incomplete file" if status["partial"] else "not installed")
                )
                self._out(
                    f"{active} {status['id']}  [{state}]  {format_bytes(status['expected_size_bytes'])}  "
                    f"{status['quantization']}  {status['license']}  {status['name']}"
                )
            self._out("Download with: python scripts/download_model.py --model-id <id>")
            return
        if sub == "switch":
            if len(tokens) != 2:
                self._error("Usage: /model switch <model-id>")
                return
            target = tokens[1]
            entry = engine.models.get_entry(target)
            if engine.current_model_id == target and engine.model_loaded:
                self._out(f"Model '{target}' is already loaded.")
                return
            self._out(f"Switching to {entry['name']} ...")
            if engine.switch_model(target):
                self._out(f"Model switched to {target}.")
                for warning in engine.load_warnings:
                    self._warn(warning)
            elif engine.model_error:
                self._error(engine.model_error)
            else:
                self._error("Model switch failed for an unknown reason.")
            return
        if sub == "info":
            info_model_id = tokens[1] if len(tokens) > 1 else None
            entry = engine.models.get_entry(info_model_id)
            status = engine.models.file_status(entry)
            plan = engine.models.plan_for(entry)
            self._heading(f"Model: {entry['name']}")
            self._out(f"ID               : {entry['id']}")
            self._out(f"Version/family   : {entry.get('version', 'n/a')} ({entry.get('family', 'n/a')})")
            self._out(f"Parameters       : {entry.get('parameters_billion', 'n/a')} billion")
            self._out(f"Quantization     : {entry.get('quantization', 'n/a')}")
            self._out(f"License          : {entry.get('license', 'n/a')} ({entry.get('license_url', '')})")
            self._out(f"Source           : {entry.get('source_page', 'n/a')}")
            self._out(
                f"Local file       : {status['path']} ({'installed' if status['installed'] else ('incomplete' if status['partial'] else 'not installed')})"
            )
            self._out(f"File size        : {format_bytes(entry['size_bytes'])}")
            self._out(
                f"Context length   : configured {engine.config.model.context_length}; native {entry.get('native_context_length', 'n/a')}"
            )
            self._out(
                f"Memory plan      : backend={plan.backend}, GPU layers={plan.gpu_layers}/{plan.total_layers}, fits={'yes' if plan.fits else 'no'}"
            )
            self._out(
                f"Estimated need   : RAM {format_mib(plan.required_ram_mb)}, VRAM {format_mib(plan.required_vram_mb)} (weights {format_mib(plan.weights_mb)}, KV cache {format_mib(plan.kv_cache_mb)}, overhead {format_mib(plan.overhead_mb)})"
            )
            for warning in plan.warnings:
                self._warn(warning)
            if engine.model_loaded and engine.current_model_id == entry["id"] and engine.backend is not None:
                info = engine.backend.info()
                self._out(
                    f"Loaded backend   : {info.backend}, GPU layers per server log: {info.gpu_layers_loaded}/{info.gpu_layers_total}, CUDA model buffer: {info.gpu_model_buffer_mb} MB"
                )
            return
        self._error("Usage: /model [list | switch <id> | info [id]]")

    # ---------------------------------------------------------------- sources
    def _sources(self) -> None:
        if not self.engine.last_sources:
            self._out(
                "No sources are attached to the last response. It used model knowledge only, or no response has been generated yet."
            )
            return
        self._heading(f"Sources for the last response ({len(self.engine.last_sources)})")
        print_sources(self.console, self.engine.last_sources, show_preview=True)

    # -------------------------------------------------------------- knowledge
    def _knowledge(self, args: str) -> None:
        engine = self.engine
        tokens = self._split(args)
        sub = tokens[0].lower() if tokens else "stats"
        rest = args.split(maxsplit=1)[1].strip() if len(tokens) > 1 else ""
        if sub == "stats":
            stats = engine.knowledge_store.stats()
            self._heading("Knowledge database")
            self._out(f"Documents        : {stats['documents']}")
            self._out(f"Chunks           : {stats['chunks']}")
            self._out(f"Database size    : {format_bytes(stats['db_size_bytes'])}")
            self._out(f"Database path    : {stats['db_path']}")
            self._out(
                f"Keyword index    : {'SQLite FTS5' if stats['fts_enabled'] else 'LIKE fallback (FTS5 unavailable)'}"
            )
            self._out(f"Embedding models : {', '.join(stats['embedding_models']) or 'none yet'}")
            if stats["categories"]:
                self._out(
                    "Categories       : "
                    + ", ".join(f"{name} ({count})" for name, count in stats["categories"].items())
                )
            if stats["last_log"]:
                last = stats["last_log"]
                self._out(f"Last log entry   : {last['timestamp']} {last['status']} - {last['title']}")
            if stats["documents"] == 0:
                self._out(
                    "The database is empty. Import a file or folder, for example: /knowledge import datasets/seed"
                )
            return
        if sub == "search":
            if not rest:
                self._error("Usage: /knowledge search <query>")
                return
            if engine.knowledge_store.chunk_count() == 0:
                self._out("The knowledge database is empty. Import documents first.")
                return
            self._out("Searching local knowledge ...")
            results = engine.search_knowledge(rest, top_k=engine.config.retrieval.top_k)
            if engine.retriever.last_error:
                self._error(f"Retrieval failed: {engine.retriever.last_error}")
                return
            if not results:
                self._out("No relevant passages found.")
                return
            self._heading(f"Search results for: {rest}")
            for index, result in enumerate(results, start=1):
                preview = " ".join(result.text.split())
                if len(preview) > 280:
                    preview = preview[:277].rstrip() + "..."
                self._out(
                    f"{index}. [{result.title}] score {result.score:.3f} (semantic {result.semantic_score:.3f}, keyword {result.keyword_score:.3f})"
                )
                self._out(f"   {result.source_name} | {result.url or 'local document'} | license: {result.license}")
                self._out(f"   {preview}")
            if engine.retriever.last_latency_seconds is not None:
                self._out(f"Search time: {engine.retriever.last_latency_seconds:.3f} s")
            return
        if sub == "import":
            if not rest:
                self._error(
                    "Usage: /knowledge import <path-or-url> [--license TEXT] [--source-name TEXT] [--category TEXT]"
                )
                return
            extra: dict[str, str | None] = {"license": None, "source_name": None, "category": None}
            has_flags = any(flag in rest for flag in ("--license", "--source-name", "--category"))
            raw_args = self._split(rest) if has_flags else [rest.strip().strip('"').strip("'")]
            positional: list[str] = []
            index = 0
            while index < len(raw_args):
                token = raw_args[index]
                if token in {"--license", "--source-name", "--category"}:
                    if index + 1 >= len(raw_args):
                        self._error(f"{token} needs a value.")
                        return
                    extra[token[2:].replace("-", "_")] = raw_args[index + 1]
                    index += 2
                else:
                    positional.append(token)
                    index += 1
            if len(positional) != 1:
                self._error(
                    "Usage: /knowledge import <path-or-url> [--license TEXT] [--source-name TEXT] [--category TEXT]"
                )
                return
            target = positional[0]
            self._out("Importing ... (the embedding model loads on first use and may be downloaded once).")
            if target.lower().startswith(("http://", "https://")):
                ingest_result = engine.ingest_url(
                    target,
                    license=extra["license"],
                    source_name=extra["source_name"],
                    category=extra["category"],
                )
                self._print_ingest_result(ingest_result)
                return
            path = Path(target).expanduser()
            batch = engine.ingest_path(
                path,
                source_name=extra["source_name"],
                license=extra["license"],
                category=extra["category"],
            )
            for ingest_result in batch.results:
                self._print_ingest_result(ingest_result)
            self._out(
                f"Summary: {batch.ingested} imported, {batch.duplicates} duplicate(s), {batch.failed} failed, {batch.chunks} chunk(s) added."
            )
            if batch.failed and not extra["license"] and not extra["source_name"]:
                pass
            if batch.ingested and any(item.status == "ingested" for item in batch.results):
                if not extra["license"]:
                    self._out(
                        "License note: files without a --license value are stored as 'Unknown - verify redistribution rights'. Use --license to record the real license."
                    )
            return
        if sub == "update":
            if len(tokens) > 2:
                self._error("Usage: /knowledge update [source-id]")
                return
            if not engine.config.internet.enabled:
                self._error(
                    "Internet access is disabled. Enable internet.enabled in config/config.yaml or set "
                    "HELIOS_INTERNET_ENABLED=true, then retry. Offline knowledge is not current by default."
                )
                return
            source_id = tokens[1] if len(tokens) == 2 else None
            self._out("Fetching permitted public sources ... (the embedding model may load on first use).")
            update_results = engine.update_knowledge(source_id)
            for update_result in update_results:
                self._out(
                    f"[{update_result.source_id}] {update_result.status}: fetched {update_result.fetched}, added {update_result.ingested}, duplicates {update_result.duplicates}, failed {update_result.failed}. {update_result.message}"
                )
                for item in update_result.items:
                    if item.get("status") != "ingested":
                        self._out(f"   - {item.get('status')}: {item.get('title')} ({item.get('message')})")
                if not update_result.items and update_result.message and update_result.status == "failed":
                    self._out(f"   {update_result.message}")
            self._out("Update complete. These items are stored as recent local knowledge, not as live web access.")
            return
        self._error("Usage: /knowledge [stats | search <query> | import <path|url> | update [source-id]]")

    def _print_ingest_result(self, result: Any) -> None:
        if result.status == "ingested":
            self._out(f"[ingested] {result.title} -> {result.doc_id} ({result.chunks} chunk(s))")
        elif result.status == "duplicate":
            self._out(f"[duplicate] {result.title} is already in the knowledge database ({result.doc_id}).")
        else:
            self._error(f"[failed] {result.title}: {result.message}")

    # ----------------------------------------------------------------- memory
    def _require_memory(self) -> bool:
        if self.engine.memory_store is None:
            self._out(
                "Persistent memory is disabled (memory.enabled: false). Only in-process temporary history is kept."
            )
            return False
        return True

    def _memory(self, args: str) -> None:
        engine = self.engine
        raw_args = args.strip()
        tokens = self._split(args)
        sub = tokens[0].lower() if tokens else ""
        raw_rest = raw_args.split(maxsplit=1)[1].strip() if len(raw_args.split(maxsplit=1)) > 1 else ""
        raw_path = raw_rest.strip().strip('"').strip("'")
        if not sub:
            if engine.memory_store is None:
                self._out("Persistent memory : disabled")
                self._out(f"Temporary history : {len(engine._ephemeral_history)} message(s) in this process only")
                self._out("Enable memory.enabled in config/config.yaml to store conversations locally.")
                return
            stats = engine.memory_store.stats()
            session = engine.memory_store.get_session(engine.session_id or "")
            self._out("Persistent memory : enabled (local SQLite only, never uploaded)")
            self._out(f"Current session   : {engine.session_id} - {session['title'] if session else 'unknown'}")
            self._out(f"Current messages  : {engine.memory_store.message_count(engine.session_id)}")
            self._out(
                f"All sessions      : {stats['sessions']}; all messages: {stats['messages']}; preferences: {stats['preferences']}"
            )
            self._out(f"Database          : {stats['db_path']} ({format_bytes(stats['db_size_bytes'])})")
            prefs = engine.memory_store.list_preferences()
            if prefs:
                self._out("Preferences       : " + ", ".join(f"{k}={v}" for k, v in prefs.items()))
            self._out(
                "Subcommands: clear [--all], search <query>, sessions, new [title], switch <id>, export [path], import <path>, pref list|set|get|delete."
            )
            return
        if sub == "clear":
            scope = "all" if "--all" in tokens[1:] else "current"
            self._out(engine.clear_memory(scope=scope))
            return
        if sub == "search":
            if len(tokens) < 2 or not rest_after(tokens, 1):
                self._error("Usage: /memory search <query>")
                return
            if not self._require_memory():
                return
            assert engine.memory_store is not None
            query = " ".join(tokens[1:])
            hits = engine.memory_store.search(query, limit=engine.config.memory.search_limit)
            if not hits:
                self._out("No stored messages matched that query.")
                return
            self._heading(f"Memory search results for: {query}")
            for hit in hits:
                snippet = " ".join(str(hit["content"]).split())
                if len(snippet) > 220:
                    snippet = snippet[:217].rstrip() + "..."
                self._out(f"[{hit['session_id']}] {hit['role']} ({hit['created_at']}): {snippet}")
            return
        if sub == "sessions":
            if not self._require_memory():
                return
            assert engine.memory_store is not None
            sessions = engine.memory_store.list_sessions()
            if not sessions:
                self._out("No saved sessions.")
                return
            self._heading("Saved sessions")
            for item in sessions:
                marker = "*" if item["id"] == engine.session_id else " "
                self._out(f"{marker} {item['id']}  {item['message_count']} msg  {item['updated_at']}  {item['title']}")
            return
        if sub == "new":
            title = " ".join(tokens[1:]) or None
            new_id = engine.new_session(title)
            if new_id is None:
                self._out("Temporary history cleared. Persistent memory is disabled, so no saved session was created.")
            else:
                self._out(f"Started new session {new_id}.")
            return
        if sub == "switch":
            if len(tokens) != 2:
                self._error("Usage: /memory switch <session-id>")
                return
            engine.switch_session(tokens[1])
            self._out(f"Switched to session {tokens[1]}.")
            return
        if sub == "export":
            self._export_memory(args.split(maxsplit=1)[1].strip() if len(tokens) > 1 else "")
            return
        if sub == "import":
            if not raw_path:
                self._error("Usage: /memory import <path-to-json-export>")
                return
            if not self._require_memory():
                return
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            session_id = engine.import_conversation(path)
            self._out(f"Imported conversation as session {session_id}. It is now the current session.")
            return
        if sub in {"pref", "preferences"}:
            if not self._require_memory():
                return
            assert engine.memory_store is not None
            if len(tokens) < 2 or tokens[1] == "list":
                prefs = engine.memory_store.list_preferences()
                if not prefs:
                    self._out("No preferences are stored.")
                else:
                    for pref_key, pref_value in prefs.items():
                        self._out(f"{pref_key} = {pref_value}")
                return
            action = tokens[1].lower()
            if action == "set" and len(tokens) >= 4:
                engine.memory_store.set_preference(tokens[2], " ".join(tokens[3:]))
                self._out(f"Preference saved: {tokens[2]} = {' '.join(tokens[3:])}")
            elif action == "get" and len(tokens) == 3:
                stored_value = engine.memory_store.get_preference(tokens[2])
                self._out(
                    f"{tokens[2]} = {stored_value}"
                    if stored_value is not None
                    else f"No preference named '{tokens[2]}'."
                )
            elif action == "delete" and len(tokens) == 3:
                removed = engine.memory_store.delete_preference(tokens[2])
                self._out(f"Deleted preference '{tokens[2]}'." if removed else f"No preference named '{tokens[2]}'.")
            else:
                self._error("Usage: /memory pref list | set <key> <value> | get <key> | delete <key>")
            return
        if sub in {"backup", "restore"}:
            self._error(f"Use /{sub} for database backup or restore.")
            return
        self._error(
            "Usage: /memory [clear [--all] | search <query> | sessions | new [title] | switch <id> | export [path] | import <path> | pref ...]"
        )

    # ---------------------------------------------------------------- history
    def _history(self) -> None:
        messages = self.engine.history_messages()
        if not messages:
            self._out("No messages in the current conversation.")
            return
        self._heading(f"Current conversation ({len(messages)} message(s))")
        for index, message in enumerate(messages, start=1):
            role = "You" if message["role"] == "user" else "Helios"
            content = str(message["content"]).strip()
            if len(content) > 1200:
                content = content[:1197].rstrip() + "..."
            self._out(f"[{index}] {role}: {content}")
            self._out("")

    # --------------------------------------------------------------- settings
    def _settings(self) -> None:
        config = asdict(self.engine.config)
        self._heading("Active settings (read-only view)")
        for name, value in _flatten(config):
            if name == "root":
                continue
            self._out(f"{name}: {value}")
        self._out("")
        self._out(
            f"Edit {self.engine.config.config_path} (or set HELIOS_CONFIG) to change settings. Restart Helios after edits."
        )

    # -------------------------------------------------------------- benchmark
    def _benchmark(self) -> None:
        if not self.engine.model_loaded:
            raise ModelNotLoadedError(self.engine.model_error or "Load a model before running the benchmark.")
        from training.evaluate import run_benchmark

        self._out("Running benchmark: two real generations (max 128 new tokens each) and one retrieval measurement.")
        report = run_benchmark(self.engine, progress=self._out)
        self._out("")
        self._heading("Benchmark results (measured on this machine)")
        self._out(f"Model            : {report['model_id']} ({report['backend']})")
        self._out(
            f"Model load time  : {report['model_load_seconds']:.3f} s"
            if report["model_load_seconds"] is not None
            else "Model load time  : not recorded in this process"
        )
        for item in report["generations"]:
            first_text = (
                f"{item['first_token_seconds']:.2f} s" if item["first_token_seconds"] is not None else "not recorded"
            )
            self._out(
                f"  {item['name']}: {item['completion_tokens']} tokens in {item['seconds']:.2f} s = {item['tokens_per_second']:.2f} tok/s ({item['token_source']}); first token {first_text}"
            )
        if report["retrieval"] is not None:
            retrieval = report["retrieval"]
            self._out(
                f"Retrieval        : {retrieval['latency_seconds']:.3f} s for {retrieval['returned']} result(s) over {retrieval['chunks']} chunk(s)"
            )
        else:
            self._out("Retrieval        : skipped (knowledge database is empty)")
        snapshot = report["system"]
        self._out(
            f"CPU / RAM during : {snapshot['cpu_percent']:.1f}% CPU, {snapshot['ram_used_mb']:.0f} / {snapshot['ram_total_mb']:.0f} MB RAM"
        )
        if snapshot.get("gpu_name"):
            self._out(
                f"GPU during       : {snapshot['gpu_name']}, {snapshot['gpu_util_percent']:.0f}% util, {snapshot['vram_used_mb']:.0f} / {snapshot['vram_total_mb']:.0f} MB VRAM"
            )
        self._out(f"Report saved     : {report['report_path']}")

    # --------------------------------------------------------------- evaluate
    def _evaluate(self, args: str) -> None:
        from training import evaluate as evaluator

        tokens = self._split(args)
        mode = tokens[0].lower() if tokens else "retrieval"
        if mode in {"retrieval", "rag"}:
            self._out("Running retrieval evaluation on the bundled mini corpus (real embeddings, temporary database).")
            report = evaluator.run_retrieval_eval(self.engine)
            self._out("")
            self._heading("Retrieval evaluation results")
            self._out(f"Queries          : {report['summary']['queries']}")
            self._out(f"Hit@1            : {report['summary']['hit_at_1']:.3f}")
            self._out(f"Hit@k            : {report['summary']['hit_at_k']:.3f} (k={report['summary']['k']})")
            self._out(f"MRR              : {report['summary']['mrr']:.3f}")
            self._out(f"Citation validity: {report['summary']['citation_validity']:.3f}")
            self._out(f"Mean latency     : {report['summary']['mean_latency_seconds']:.3f} s")
            self._out(f"Embedding model  : {report['embedding_model']}")
            self._out(f"Report saved     : {report['report_path']}")
            return
        if mode == "generation":
            if not self.engine.model_loaded:
                raise ModelNotLoadedError(
                    self.engine.model_error or "Load a model before running generation evaluation."
                )
            limit = int(tokens[1]) if len(tokens) > 1 else 10
            if limit < 1:
                raise EngineError("Limit must be at least 1.")
            self._out(
                f"Running generation evaluation (max {limit} item(s), keyword coverage scoring, real model responses) ..."
            )
            report = evaluator.run_generation_eval(self.engine, limit=limit, progress=self._out)
            self._out("")
            self._heading("Generation evaluation results")
            self._out(f"Items scored     : {report['summary']['items']}/{report['summary']['available_items']}")
            self._out(f"Keyword coverage : {report['summary']['keyword_coverage']:.3f}")
            self._out(
                "Category scores  : " + ", ".join(f"{k}={v:.3f}" for k, v in report["summary"]["by_category"].items())
            )
            self._out(f"Mean speed       : {report['summary']['mean_tokens_per_second']:.2f} tok/s")
            self._out(f"Model            : {report['model_id']}")
            self._out(f"Report saved     : {report['report_path']}")
            self._out("Keyword coverage is a rough local check, not a standardized benchmark score.")
            return
        self._error("Usage: /evaluate [retrieval | generation [limit]]")

    # ------------------------------------------------------------------ debug
    def _debug(self, args: str) -> None:
        raw_args = args.strip()
        tokens = self._split(raw_args) if raw_args else []
        sub = tokens[0].lower() if tokens else ""
        if sub in {"on", "off"}:
            enabled = sub == "on"
            self.engine.developer_mode = enabled
            self._out(f"Developer mode {'enabled' if enabled else 'disabled'} for this process.")
            return
        if sub == "export":
            raw_rest = raw_args.split(maxsplit=1)[1].strip() if len(raw_args.split(maxsplit=1)) > 1 else ""
            raw_path = raw_rest.strip().strip('"').strip("'") or None
            destination = None
            if raw_path:
                destination = Path(raw_path).expanduser()
                if not destination.is_absolute():
                    destination = self.engine.config.reports_dir / destination
            path = self.engine.write_diagnostics(destination)
            self._out(f"Diagnostic report saved: {path}")
            return
        if sub:
            self._error("Usage: /debug [on | off | export [path]]")
            return
        data = self.engine.diagnostics()
        self._heading("Developer diagnostics")
        self._out(f"Developer mode   : {'on' if self.engine.developer_mode else 'off'}")
        self._out(f"Config file      : {data['config_path']}")
        model = data["model"]
        self._out(
            f"Model            : {model['active_id']}; loaded={model['loaded']}; error={model['error'] or 'none'}"
        )
        plan = model["plan"]
        if plan:
            self._out(
                f"GPU plan         : backend={plan['backend']}, layers={plan['gpu_layers']}/{plan['total_layers']}, need RAM {plan['required_ram_mb']} MB, VRAM {plan['required_vram_mb']} MB, fits={plan['fits']}"
            )
        backend = model["backend"]
        if backend:
            self._out(
                f"Backend actual   : {backend['backend']}, executable={backend['executable']}, port={backend['port']}, load={backend['load_seconds']} s, GPU layers loaded={backend['gpu_layers_loaded']}/{backend['gpu_layers_total']}, CUDA buffer={backend['gpu_model_buffer_mb']} MB"
            )
        perf = data["performance"]
        self._out(
            f"Performance      : model load={perf['model_load_seconds']} s, last retrieval={perf['last_retrieval_seconds']} s, recorded generations={perf['recorded_generations']}"
        )
        last_gen = perf["last_generation"]
        if last_gen:
            self._out(
                f"Last generation  : {last_gen['completion_tokens']} tokens, {last_gen['tokens_per_second']} tok/s, context chars={last_gen['context_chars']}, token source={last_gen['token_source']}"
            )
        self._out(
            f"Memory           : enabled={data['memory']['enabled']}, session={data['memory']['session_id']}, stats={data['memory']['stats']}"
        )
        self._out(
            f"Knowledge        : documents={data['knowledge']['documents']}, chunks={data['knowledge']['chunks']}, db={data['knowledge']['db_size_bytes']} bytes, embedding models={data['knowledge']['embedding_models']}"
        )
        retrieval = data["last_retrieval"]
        self._out(
            f"Last retrieval   : latency={retrieval['latency_seconds']} s, candidates={retrieval['candidates']}, error={retrieval['error'] or 'none'}"
        )
        for item in retrieval["results"]:
            self._out(
                f"  [{item['citation']}] {item['title']} score={item['score']:.3f} (semantic {item['semantic_score']:.3f}, keyword {item['keyword_score']:.3f})"
            )
        self._out(
            f"Training ckpts   : {len(data['training_checkpoints'])} checkpoint folder(s) found"
            + (": " + ", ".join(data["training_checkpoints"][:5]) if data["training_checkpoints"] else "")
        )
        self._out(f"Log file         : {self.engine.config.logging.file}")
        for line in data["log_tail"][-8:]:
            self._out(f"  {line}")
        self._out(
            "Use /debug export [path] to save the full diagnostic report (no environment variables or credentials are included)."
        )

    # ------------------------------------------------------- export / backup
    def _export_memory(self, args: str) -> None:
        fmt = "markdown"
        text = args.strip()
        match = re.search(r"(?:^|\s)--format(?:=|\s+)(\S+)", text)
        explicit_format = match is not None
        if match is not None:
            fmt = match.group(1).lower()
            text = (text[: match.start()] + text[match.end() :]).strip()
        if fmt == "md":
            fmt = "markdown"
        if fmt not in {"markdown", "json", "md"}:
            raise EngineError("Export format must be markdown or json.")
        path_arg = text.strip().strip('"').strip("'") or None
        destination: Path | None = None
        if path_arg:
            destination = Path(path_arg).expanduser()
            if not destination.is_absolute():
                destination = self.engine.config.exports_dir / destination
            if destination.suffix.lower() == ".json" and not explicit_format:
                fmt = "json"
        path = self.engine.export_conversation(fmt, destination)
        self._out(f"Conversation exported ({fmt}): {path}")

    def _export(self, args: str) -> None:
        self._export_memory(args)

    def _backup(self) -> None:
        path = self.engine.backup_memory(self.engine.config.backups_dir)
        self._out(f"Memory backup created and verified: {path}")

    def _restore(self, args: str) -> CommandOutcome:
        raw_path = args.strip().strip('"').strip("'")
        if not raw_path:
            self._error("Usage: /restore <backup-file>")
            return CommandOutcome(handled=True)
        if self.engine.memory_store is None:
            self._out("Persistent memory is disabled. Nothing to restore.")
            return CommandOutcome(handled=True)
        path = _resolve_with_fallback(raw_path, Path.cwd(), self.engine.config.backups_dir)
        if not path.is_file():
            self._error(f"Backup file not found: {path}")
            return CommandOutcome(handled=True)
        self._out(f"Restoring replaces the current memory database with: {path}")
        try:
            answer = self.input_func("Type RESTORE to confirm: ")
        except (EOFError, KeyboardInterrupt):
            self._out("\nRestore cancelled.")
            return CommandOutcome(handled=True)
        if answer.strip() != "RESTORE":
            self._out("Restore cancelled. Memory was not changed.")
            return CommandOutcome(handled=True)
        result = self.engine.restore_memory(path)
        self._out(
            f"Memory restored: {result['sessions']} session(s), {result['messages']} message(s). Current session is {self.engine.session_id}."
        )
        return CommandOutcome(handled=True)

    # ---------------------------------------------------------------- profile
    def switch_profile(self, target: str) -> bool | None:
        """Apply a Low/Efficient/Max profile and reload the model when it is loaded."""
        from core.profiles import activate_profile

        engine = self.engine
        profile, reloaded = activate_profile(engine, target)
        self._out(f"Profile set to {profile.name}: {profile.summary}")
        self._out(
            f"  context {profile.context_length} tokens, max answer {profile.max_tokens} tokens, "
            f"{profile.retrieval_top_k} sources, history {profile.max_history_messages} messages"
        )
        if reloaded is None:
            self._out("The model is not loaded. The new settings apply the next time it loads.")
        elif reloaded:
            if engine.model_loaded and engine.backend is not None:
                info = engine.backend.info()
                load_text = f" in {info.load_seconds:.2f} s" if isinstance(info.load_seconds, float) else ""
                self._out(f"Model reloaded with the {profile.name} profile on {info.backend.upper()}{load_text}.")
            else:
                self._out(f"Model reloaded with the {profile.name} profile.")
        else:
            self._warn(
                f"The model could not reload with the {profile.name} profile: {engine.model_error or 'unknown error'}"
            )
            self._out("Use /model to check the model, or choose another profile from /menu.")
        return reloaded

    def _profile(self, args: str) -> None:
        engine = self.engine
        tokens = self._split(args)
        current = get_profile(engine.config.profile)
        if not tokens:
            self._heading("Performance profile")
            self._out(f"Active profile: {current.name} ({current.id}) - {current.summary}")
            for name, value in profile_settings(current.id):
                self._out(f"  {name}: {value}")
            self._out("")
            self._out("Available profiles:")
            for profile_id in PROFILE_ORDER:
                profile = PROFILES[profile_id]
                marker = "*" if profile_id == current.id else " "
                self._out(
                    f" {marker} {profile.name:<9} {profile.summary} "
                    f"[context {profile.context_length}, max {profile.max_tokens} tokens]"
                )
            self._out("Switch with: /profile low | efficient | max")
            return
        if len(tokens) != 1:
            raise EngineError("Usage: /profile [low | efficient | max]")
        target = tokens[0].lower()
        if target not in PROFILES:
            raise EngineError(f"Unknown profile '{tokens[0]}'. Choose one of: {', '.join(PROFILE_ORDER)}.")
        if target == current.id:
            self._out(f"Profile {current.name} is already active.")
            return
        self.switch_profile(target)

    # ------------------------------------------------------------------- code
    def _print_token(self, token: str) -> None:
        self.console.print(token, end="", markup=False, highlight=False, soft_wrap=True)

    def generate_code_interactive(
        self,
        task: str,
        *,
        language: str | None = None,
        run_now: bool = False,
        assistant: CodeAssistant | None = None,
    ) -> None:
        engine = self.engine
        if not engine.model_loaded:
            raise ModelNotLoadedError(
                engine.model_error or "No language model is loaded. Install one and use /model switch <id>."
            )
        helper = assistant or CodeAssistant(engine)
        self._out("Writing code with Helios Code ...")
        self._out("")
        self.console.print("Helios Code: ", style="bold magenta", end="", markup=False)
        result = helper.create(task, language, on_token=self._print_token)
        self._out("")
        self._out("")
        if result.path is not None:
            self._out(f"Saved: {result.path} ({result.language})")
        metrics = result.metrics or {}
        if metrics.get("completion_tokens"):
            self._out(
                f"[Helios Code: {metrics.get('completion_tokens')} tokens | "
                f"{float(metrics.get('tokens_per_second', 0.0)):.1f} tok/s | "
                f"{float(metrics.get('seconds', 0.0)):.2f} s]",
                style="dim",
            )
        if runner_available(result.language) is None:
            self._out(
                f"Note: running is supported for Python and JavaScript only. The {result.language} file was saved."
            )
            return
        if not run_now:
            try:
                answer = self.input_func("Run it now? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                self._out("")
                answer = ""
            if answer not in {"y", "yes"}:
                self._out("Not run. Use /code run <file> later if you want to run it.")
                return
        self._run_result(helper, result)

    def _run_result(self, assistant: CodeAssistant, result: Any) -> None:
        self._out(f"Running {result.path.name if result.path else 'code'} ...")
        try:
            finished = assistant.run_and_repair(result, on_event=lambda message: self._out(message, style="yellow"))
        except CodingError as exc:
            self._error(str(exc))
            return
        self._print_run_result(finished.path, finished.run, finished.attempts)

    def _print_run_result(self, path: Path | None, run: CodeRunResult | None, attempts: int = 1) -> None:
        if run is None:
            return
        if path is not None:
            self._out(f"Code file: {path}")
        if run.exit_code == 0:
            status = f"passed in {run.seconds:.2f} s"
            style = "bold green"
        elif run.timed_out:
            status = f"timed out after {run.seconds:.2f} s"
            style = "bold yellow"
        else:
            status = f"failed with exit code {run.exit_code} in {run.seconds:.2f} s"
            style = "bold red"
        attempt_text = f", {attempts} generation attempt(s)" if attempts > 1 else ""
        self._out(f"Run result: {status} ({run.runner or 'runner'}{attempt_text})", style=style)
        if run.output:
            self._out("Output:")
            for line in run.output.splitlines():
                self._out(f"  {line}")
        else:
            self._out("Output: (the program printed nothing)")
        if run.exit_code != 0:
            self._out(f"To run it again later: /code run {path.name if path else '<file>'}")

    def _run_saved_file(self, assistant: CodeAssistant, path: Path) -> None:
        language = language_for_path(path)
        if runner_available(language) is None:
            raise EngineError(
                f"Cannot run {language} files here. Running is supported for Python and JavaScript (Node.js)."
            )
        self._out(f"Running {path.name} ...", style="bold")
        run = assistant.run_file(path, language)
        self._print_run_result(path, run)

    def _code(self, args: str) -> None:
        engine = self.engine
        raw = args.strip()
        if not raw:
            self._out("Usage: /code <task> [--lang <language>] [--run]")
            self._out("       /code list")
            self._out("       /code run <file>")
            return
        assistant = CodeAssistant(engine)
        tokens = self._split(raw)
        sub = tokens[0].lower()
        if sub == "list":
            files = assistant.list_files()
            if not files:
                self._out("No code files saved yet. Use /code <task> to create one.")
                return
            self._heading("Saved code files")
            for path in files:
                try:
                    size = format_bytes(path.stat().st_size)
                except OSError:
                    size = "?"
                self._out(f"  {path.name}  ({size}, {language_for_path(path)})")
            self._out(f"Folder: {assistant.code_dir}")
            return
        if sub == "run":
            parts = raw.split(maxsplit=1)
            raw_path = parts[1].strip().strip('"').strip("'") if len(parts) > 1 else ""
            if not raw_path:
                self._error("Usage: /code run <file>")
                return
            path = assistant.resolve_file(raw_path)
            if not path.is_file():
                self._error(f"Code file not found: {path}")
                return
            self._run_saved_file(assistant, path)
            return
        language: str | None = None
        run_now = False
        task_words: list[str] = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if token in {"--lang", "--language"}:
                if index + 1 >= len(tokens):
                    raise EngineError("Usage: --lang <language>, for example --lang python.")
                language = tokens[index + 1]
                index += 2
                continue
            if token.startswith("--lang=") or token.startswith("--language="):
                language = token.split("=", 1)[1]
                index += 1
                continue
            if token == "--run":
                run_now = True
                index += 1
                continue
            task_words.append(token)
            index += 1
        task = " ".join(task_words).strip()
        if not task:
            raise EngineError(
                "Describe what the code should do. Example: /code write a Python program that prints prime numbers up to 50"
            )
        self.generate_code_interactive(task, language=language, run_now=run_now, assistant=assistant)

    # ---------------------------------------------------------------- version
    def _version(self) -> None:
        self._out(f"{APP_NAME} {VERSION}")
        self._out(TAGLINE)
        self._out(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({platform.machine()})")
        self._out(f"llama.cpp runtime release: {self.engine.config.server.llama_version}")
        self._out(f"Default model registry: {self.engine.config.registry_path}")


def rest_after(tokens: list[str], start: int) -> str:
    return " ".join(tokens[start:]).strip() if len(tokens) > start else ""
