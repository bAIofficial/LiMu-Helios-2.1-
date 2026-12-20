"""Interactive terminal interface for LiMu Helios 2.1."""

from __future__ import annotations

import sys
from collections.abc import Callable

from rich.console import Console

from core.coding import CodeAssistant, CodingError
from core.configuration import ConfigError, load_config
from core.engine import EngineError, HeliosEngine, ModelNotLoadedError
from core.hardware import runtime_available
from core.inference import InferenceError
from core.logging import get_logger
from core.profiles import PROFILES, apply_profile, get_profile, saved_profile_id
from terminal.commands import CommandDispatcher
from terminal.formatting import format_bytes, format_mib, make_console, print_banner
from terminal.menu import MENU_CHOICES, print_main_menu
from terminal.streaming import render_response

log = get_logger("terminal")


class TerminalInterface:
    def __init__(
        self,
        engine: HeliosEngine,
        *,
        console: Console | None = None,
        input_func: Callable[[str], str] = input,
    ) -> None:
        self.engine = engine
        self.console = console or make_console(color=engine.config.ui.color)
        self.input_func = input_func
        self.dispatcher = CommandDispatcher(engine, self.console, input_func)

    def _out(self, text: str = "", *, style: str | None = None) -> None:
        self.console.print(text, style=style, markup=False, highlight=False, soft_wrap=True)

    def startup(self, *, load_model: bool = True) -> None:
        engine = self.engine
        config = engine.config
        print_banner(self.console)
        self._out("")
        self._out("SYSTEM STATUS: INITIALIZING")
        profile = get_profile(config.profile)
        self._out(f"PROFILE: {profile.name.upper()} - {profile.summary}")
        cpu_ready = runtime_available(config.runtime_dir, "cpu")
        cuda_ready = runtime_available(config.runtime_dir, "cuda")
        if config.helios.runtime == "helios":
            self._out("INFERENCE ENGINE: NATIVE HELIOS (PyTorch, trained from scratch)")
        else:
            self._out("INFERENCE ENGINE: CHECKING")
            self._out(
                f"  llama.cpp {config.server.llama_version}: CPU runtime {'found' if cpu_ready else 'missing'}; "
                f"CUDA runtime {'found' if cuda_ready else 'missing'}"
            )
        self._out("GPU: DETECTING")
        hardware = engine.hardware
        if hardware.gpus:
            for gpu in hardware.gpus:
                self._out(
                    f"  GPU {gpu.index}: {gpu.name} - {format_mib(gpu.vram_free_mb)} free / "
                    f"{format_mib(gpu.vram_total_mb)} total VRAM, driver {gpu.driver_version}"
                )
        else:
            self._out("  No NVIDIA GPU detected. CPU inference is available.")
        self._out(
            f"  CPU: {hardware.logical_cores} logical cores; RAM: {format_mib(hardware.ram_available_mb)} free / "
            f"{format_mib(hardware.ram_total_mb)} total"
        )
        self._out("KNOWLEDGE DATABASE: CHECKING")
        kstats = engine.knowledge_store.stats()
        self._out(
            f"  SQLite ready: {kstats['documents']} document(s), {kstats['chunks']} chunk(s), "
            f"{format_bytes(kstats['db_size_bytes'])}; FTS5 {'on' if kstats['fts_enabled'] else 'off'}"
        )
        self._out("MEMORY: INITIALIZING")
        if engine.memory_store is not None:
            mstats = engine.memory_store.stats()
            session = engine.memory_store.get_session(engine.session_id or "")
            title = session["title"] if session else "unknown"
            self._out(
                f"  Persistent local memory enabled: session {engine.session_id} '{title}', {mstats['messages']} stored message(s)"
            )
        else:
            self._out(
                "  Persistent memory disabled by configuration. Conversation history is kept only in this process."
            )
        if load_model:
            if config.helios.runtime == "helios":
                self._out(f"MODEL: LOADING native Helios from-scratch checkpoint ({config.helios.checkpoint})")
                self._out("  Random-initialized Helios Transformer, trained locally. No pretrained weights are used.")
            else:
                entry = engine.models.get_entry()
                self._out(f"MODEL: LOADING {entry['name']} ({entry['id']})")
                self._out(
                    f"  Context length: {config.model.context_length} tokens. Checking memory plan and runtime ..."
                )
            with self.console.status("Loading model ...", spinner="dots"):
                engine.initialize(load_model=True)
        else:
            engine.initialize(load_model=False)
        if engine.retrieval_warning:
            self._out("")
            self._out(f"Warning: local retrieval is unavailable: {engine.retrieval_warning}", style="yellow")
        self._out("")
        if engine.model_loaded and engine.backend is not None:
            info = engine.backend.info()
            if info.executable and "helios_lm" in info.executable:
                self._out(
                    f"MODEL: READY (native Helios from scratch on {info.backend.upper()}, "
                    f"context {info.context_length} tokens) in {info.load_seconds:.2f} s"
                    if isinstance(info.load_seconds, float)
                    else f"MODEL: READY (native Helios from scratch on {info.backend.upper()})"
                )
            elif info.backend == "cuda":
                layer_text = (
                    f"{info.gpu_layers_loaded}/{info.gpu_layers_total} layers on GPU"
                    if info.gpu_layers_loaded is not None and info.gpu_layers_total is not None
                    else f"{info.gpu_layers_requested} layers requested"
                )
                buffer_text = (
                    f", CUDA model buffer {info.gpu_model_buffer_mb:.0f} MB"
                    if info.gpu_model_buffer_mb is not None
                    else ""
                )
                self._out(
                    f"MODEL: READY on CUDA ({layer_text}{buffer_text}, port 127.0.0.1:{info.port}) in {info.load_seconds:.2f} s"
                )
                if engine.load_warnings:
                    for warning in engine.load_warnings:
                        self._out(f"Warning: {warning}", style="yellow")
            else:
                self._out(f"MODEL: READY on CPU (port 127.0.0.1:{info.port}) in {info.load_seconds:.2f} s")
                for warning in engine.load_warnings:
                    self._out(f"Note: {warning}", style="yellow")
        else:
            self._out("MODEL: NOT LOADED")
            if engine.model_error:
                self._out(f"  Reason: {engine.model_error}", style="yellow")
            if config.helios.runtime == "helios":
                self._out(
                    f"  Native Helios checkpoint: {config.helios.checkpoint} (edit helios.checkpoint in config/config.yaml)."
                )
            else:
                active = engine.models.active_model_id()
                self._out(f"  Install a model with: python scripts/download_model.py --model-id {active}")
                if not cpu_ready and not cuda_ready:
                    self._out("  Runtime binaries are also missing: python scripts/setup_runtime.py")
            self._out("  You can still use /help, /knowledge import, /settings and other commands.")
        self._out("")
        if engine.model_loaded:
            self._out("SYSTEM STATUS: READY", style="bold green")
        else:
            self._out("SYSTEM STATUS: READY WITHOUT MODEL", style="bold yellow")
        self._out("Type /help for commands. Type /exit to quit.")

    def select_profile(self, target: str) -> bool | None:
        """Switch the Low/Efficient/Max profile and reload the model when loaded."""
        self._out("")
        return self.dispatcher.switch_profile(target)

    def run_menu(self) -> None:
        """Show the main menu until the user exits or input ends."""
        while True:
            self._out("")
            print_main_menu(self.console, PROFILES[self.engine.config.profile], self.engine.model_loaded)
            try:
                choice = self.input_func("Select an option [1-7]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                self._out("\nGoodbye.")
                break
            action = MENU_CHOICES.get(choice)
            if action is None:
                if choice:
                    self._out(
                        "Unknown option. Enter a number from 1 to 7, or a name such as chat, code, low, efficient, max."
                    )
                continue
            if action == "exit":
                self._out("Goodbye.")
                break
            if action in {"chat", "code"}:
                self._out("")
                if self.run(mode=action):
                    break
            elif action in PROFILES:
                self.select_profile(action)
            elif action == "status":
                self.dispatcher.run("/info")
                self.dispatcher.run("/stats")

    def run(self, mode: str = "chat") -> bool:
        """Run the chat or code loop. Return True when the whole app should exit."""
        prompt = "\nHelios > " if mode == "chat" else "\nHelios code > "
        while True:
            try:
                raw = self.input_func(prompt)
            except (EOFError, KeyboardInterrupt):
                self._out("\nGoodbye.")
                return True
            line = raw.strip()
            if not line:
                continue
            if line.startswith("/"):
                outcome = self.dispatcher.run(line)
                if outcome.should_exit:
                    return True
                if outcome.return_to_menu:
                    return False
                continue
            if mode == "code":
                self.respond_code(line)
            else:
                self.respond(line)

    def respond_code(self, user_text: str) -> None:
        if not self.engine.model_loaded:
            message = self.engine.model_error or "No language model is loaded."
            self._out(f"Cannot write code yet: {message}")
            if self.engine.config.helios.runtime == "helios":
                self._out("Check that helios.checkpoint points to a trained checkpoint in config/config.yaml.")
            else:
                self._out(
                    "Use /model list to see models, then install one with scripts/download_model.py and /model switch <id>."
                )
            return
        self._out("")
        try:
            self.dispatcher.generate_code_interactive(user_text, assistant=CodeAssistant(self.engine))
        except KeyboardInterrupt:
            self._out("\n[Code generation cancelled.]")
        except ModelNotLoadedError as exc:
            self._out("")
            self._out(f"Cannot write code: {exc}")
        except (EngineError, InferenceError, CodingError) as exc:
            self._out("")
            self._out(f"Error during code generation: {exc}", style="bold red")
        except Exception as exc:
            log.exception("Unexpected code failure")
            self._out("")
            self._out(f"Unexpected error during code generation: {exc}", style="bold red")

    def respond(self, user_text: str) -> None:
        if not self.engine.model_loaded:
            message = self.engine.model_error or "No language model is loaded."
            self._out(f"Cannot answer yet: {message}")
            if self.engine.config.helios.runtime == "helios":
                self._out("Check that helios.checkpoint points to a trained checkpoint in config/config.yaml.")
            else:
                self._out(
                    "Use /model list to see models, then install one with scripts/download_model.py and /model switch <id>."
                )
            return
        self._out("")
        try:
            self.console.print("Helios: ", style="bold cyan", end="", markup=False)
            render_response(self.console, self.engine, user_text)
        except KeyboardInterrupt:
            self._out("\n[Generation cancelled. The partial answer was not saved.]")
        except ModelNotLoadedError as exc:
            self._out("")
            self._out(f"Cannot answer: {exc}")
        except (EngineError, InferenceError) as exc:
            self._out("")
            self._out(f"Error during generation: {exc}", style="bold red")
        except Exception as exc:
            log.exception("Unexpected chat failure")
            self._out("")
            self._out(f"Unexpected error during generation: {exc}", style="bold red")
        if self.engine.retriever.last_error:
            self._out(
                f"Note: retrieval failed for this turn ({self.engine.retriever.last_error}). The answer used model knowledge only.",
                style="yellow",
            )


def run_cli(config_path: str | None = None) -> int:
    engine: HeliosEngine | None = None
    try:
        config = load_config(config_path)
        saved = saved_profile_id(config.state_file)
        if saved is not None and saved != config.profile:
            apply_profile(config, saved, persist=False)
        engine = HeliosEngine(config)
        interface = TerminalInterface(engine)
        interface.startup(load_model=True)
        interface.run_menu()
        return 0
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except Exception as exc:
        log.exception("Fatal terminal error")
        print(f"Fatal error: {exc}", file=sys.stderr)
        print(
            f"See the log for details: {getattr(engine.config.logging, 'file', 'data/logs/helios.log') if engine else 'data/logs/helios.log'}",
            file=sys.stderr,
        )
        return 1
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:  # pragma: no cover - best-effort shutdown
                log.exception("Error during shutdown")
