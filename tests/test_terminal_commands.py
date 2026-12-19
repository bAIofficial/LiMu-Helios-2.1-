"""Tests for the terminal interface and every slash command family."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from core.configuration import PROJECT_ROOT
from core.engine import HeliosEngine
from terminal.commands import CommandDispatcher
from terminal.formatting import make_console
from terminal.interface import TerminalInterface
from terminal.streaming import render_response
from tests.conftest import FakeBackend, attach_fake_backend, fake_hardware, make_test_config


@pytest.fixture
def engine(tmp_path: Path):
    config = make_test_config(tmp_path)
    instance = HeliosEngine(config, hardware=fake_hardware())
    attach_fake_backend(instance)
    yield instance
    instance.close()


def _console() -> tuple[Console, StringIO]:
    stream = StringIO()
    return make_console(color=False, file=stream, width=200), stream


def _dispatcher(engine: HeliosEngine, answers: list[str] | None = None) -> tuple[CommandDispatcher, StringIO]:
    console, stream = _console()
    queue = list(answers or [])

    def input_func(prompt: str) -> str:
        if not queue:
            raise AssertionError(f"Unexpected confirmation prompt: {prompt}")
        return queue.pop(0)

    return CommandDispatcher(engine, console, input_func=input_func), stream


def _ingest_with_toy(engine: HeliosEngine) -> None:
    from knowledge.ingestion import KnowledgeIngestion
    from knowledge.retriever import Retriever
    from tests.conftest import ToyEmbeddings

    toy = ToyEmbeddings()
    engine.embeddings = toy
    engine.retriever = Retriever(engine.knowledge_store, toy, engine.config.retrieval, engine.config.ui)
    engine.ingestion = KnowledgeIngestion(engine.config, engine.knowledge_store, toy)
    batch = engine.ingest_path(
        PROJECT_ROOT / "datasets" / "seed", source_name="Helios seed notes", license="CC0-1.0", category="Seed"
    )
    assert batch.ingested == 4


def test_help_lists_every_required_command(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    dispatcher.run("/help")
    output = stream.getvalue()
    for required in (
        "/help",
        "/info",
        "/stats",
        "/model",
        "/model list",
        "/model switch",
        "/model info",
        "/sources",
        "/knowledge stats",
        "/knowledge search",
        "/knowledge import",
        "/knowledge update",
        "/memory",
        "/memory clear",
        "/history",
        "/clear",
        "/settings",
        "/benchmark",
        "/evaluate",
        "/debug",
        "/export",
        "/backup",
        "/restore",
        "/version",
        "/exit",
    ):
        assert required in output, required


def test_info_version_settings_and_stats(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    dispatcher.run("/info")
    dispatcher.run("/version")
    dispatcher.run("/settings")
    dispatcher.run("/stats")
    output = stream.getvalue()
    assert "LiMu Helios 2.1" in output
    assert "fake-model" in output
    assert "Independent Intelligence. Local Knowledge. Open Development." in output
    assert "model.context_length: 4096" in output
    assert "CPU usage" in output
    assert "RAM usage" in output
    assert "GPU" in output
    assert "Knowledge DB" in output
    assert "Memory DB" in output


def test_unknown_command_and_empty_stats(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    outcome = dispatcher.run("/nope")
    assert outcome.handled is True and outcome.should_exit is False
    dispatcher.run("/knowledge search")  # missing query -> readable error
    dispatcher.run("/knowledge stats")
    output = stream.getvalue()
    assert "Unknown command: /nope" in output
    assert "Usage: /knowledge search" in output
    assert "The database is empty" in output


def test_model_commands(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    for command in (
        "/model",
        "/model list",
        "/model info",
        "/model info qwen2.5-0.5b-instruct-q4_k_m",
        "/model switch qwen2.5-1.5b-instruct-q4_k_m",
        "/model switch missing-model",
        "/model switch",
        "/model bogus",
    ):
        assert dispatcher.run(command).handled is True
    output = stream.getvalue()
    assert "Active model: Qwen2.5-1.5B-Instruct (Q4_K_M)" in output
    assert "Loaded: yes" in output
    assert "Backend: cpu" in output
    assert "qwen2.5-1.5b-instruct-q4_k_m" in output
    assert "not installed" in output
    assert "Memory plan" in output
    assert "Unknown model id" in output
    assert "Usage: /model switch" in output
    assert "Usage: /model [list" in output
    assert engine.model_loaded is True  # failed switch did not unload the current fake backend


def test_knowledge_import_search_stats_and_sources(engine: HeliosEngine) -> None:
    _ingest_with_toy(engine)
    dispatcher, stream = _dispatcher(engine)
    dispatcher.run("/knowledge stats")
    dispatcher.run("/knowledge search photosynthesis carbon dioxide")
    output = stream.getvalue()
    assert "Documents        : 4" in output
    assert "Photosynthesis" in output
    assert "semantic" in output and "keyword" in output

    # A grounded reply is rendered with streamed tokens, stats and source lines.
    console, reply_stream = _console()
    engine.backend.reply_parts = ["Plants absorb carbon dioxide and release oxygen [S1]."]  # type: ignore[union-attr]
    result = render_response(console, engine, "What do plants absorb and release during photosynthesis?")
    rendered = reply_stream.getvalue()
    assert result.text.startswith("Plants absorb")
    assert "Sources:" in rendered
    assert "[S1] Photosynthesis: a short seed note" in rendered
    assert "Helios:" in rendered and "tok/s" in rendered

    dispatcher.run("/sources")
    assert "[S1] Photosynthesis: a short seed note" in stream.getvalue()
    assert "License: CC0-1.0" in stream.getvalue()


def test_non_streaming_mode_and_empty_sources(engine: HeliosEngine) -> None:
    console, stream = _console()
    engine.config.ui.stream = False
    result = render_response(console, engine, "Hello")
    assert result.text == "Helios is local."
    assert "Helios is local." in stream.getvalue()
    assert "Sources:" not in stream.getvalue()
    dispatcher, out = _dispatcher(engine)
    dispatcher.run("/sources")
    assert "No sources are attached" in out.getvalue()


def test_memory_commands_preferences_export_backup_restore(engine: HeliosEngine) -> None:
    engine.chat("Remember that the test port is 7420.")  # type: ignore[union-attr]
    engine.chat("Which port did I mention?")  # type: ignore[union-attr]
    dispatcher, stream = _dispatcher(engine, answers=["RESTORE"])
    dispatcher.run("/memory")
    dispatcher.run("/memory pref set answer_style concise")
    dispatcher.run("/memory pref list")
    dispatcher.run("/memory pref get answer_style")
    dispatcher.run("/memory search 7420")
    dispatcher.run("/memory sessions")
    dispatcher.run("/export chat.md")
    dispatcher.run("/memory export chat.json --format json")
    dispatcher.run("/backup")
    output = stream.getvalue()
    assert "Persistent memory : enabled" in output
    assert "answer_style = concise" in output
    assert "7420" in output
    assert "Saved sessions" in output
    assert (engine.config.exports_dir / "chat.md").is_file()
    assert (engine.config.exports_dir / "chat.json").is_file()
    backups = sorted(engine.config.backups_dir.glob("memory-*.db"))
    assert len(backups) == 1
    assert "Memory backup created and verified" in output

    # Import the JSON export as a new session, then clear everything and restore the backup.
    dispatcher.run(f"/memory import {engine.config.exports_dir / 'chat.json'}")
    assert "Imported conversation as session" in stream.getvalue()
    dispatcher.run("/memory clear --all")
    assert engine.memory_store.message_count() == 0  # type: ignore[union-attr]
    dispatcher.run(f"/restore {backups[0]}")
    assert "Memory restored: 1 session(s), 4 message(s)" in stream.getvalue()
    assert engine.memory_store.message_count() == 4  # type: ignore[union-attr]

    # A cancelled or missing restore leaves memory unchanged.
    dispatcher2, stream2 = _dispatcher(engine, answers=["no"])
    dispatcher2.run(f"/restore {backups[0]}")
    assert "Restore cancelled" in stream2.getvalue()
    assert engine.memory_store.message_count() == 4  # type: ignore[union-attr]
    dispatcher2.run("/restore missing-backup.db")
    assert "Backup file not found" in stream2.getvalue()


def test_history_clear_new_session_and_memory_clear(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    dispatcher.run("/history")
    engine.chat("First question")  # type: ignore[union-attr]
    dispatcher.run("/history")
    dispatcher.run("/clear")
    dispatcher.run("/memory new Second session")
    dispatcher.run("/history")
    engine.chat("Second question")  # type: ignore[union-attr]
    dispatcher.run("/history")
    dispatcher.run("/memory clear")
    dispatcher.run("/memory bogus")
    output = stream.getvalue()
    assert output.count("No messages in the current conversation") == 2
    assert "First question" in output and "Second question" in output
    assert "Screen clear is only available" in output
    assert "Started new session" in output
    assert "Cleared 2 message(s) from the current session" in output
    assert "Usage: /memory" in output


def test_memory_commands_when_persistent_memory_disabled(tmp_path: Path) -> None:
    config = make_test_config(tmp_path, memory_enabled=False)
    instance = HeliosEngine(config, hardware=fake_hardware())
    try:
        attach_fake_backend(instance)
        dispatcher, stream = _dispatcher(instance)
        for command in (
            "/memory",
            "/memory search hello",
            "/memory sessions",
            "/memory pref list",
            "/backup",
            "/restore x.db",
        ):
            dispatcher.run(command)
        output = stream.getvalue()
        assert "Persistent memory is disabled" in output
        assert output.count("Persistent memory is disabled") >= 4
    finally:
        instance.close()


def test_debug_settings_and_safety_export(engine: HeliosEngine) -> None:
    _ingest_with_toy(engine)
    engine.chat("What is photosynthesis?")  # type: ignore[union-attr]
    dispatcher, stream = _dispatcher(engine)
    dispatcher.run("/settings")
    dispatcher.run("/debug on")
    dispatcher.run("/debug")
    dispatcher.run("/debug export diag.json")
    dispatcher.run("/debug bogus")
    output = stream.getvalue()
    assert "outer.name" not in output
    assert "model.context_length: 4096" in output
    assert "Developer mode enabled" in output
    assert "Developer diagnostics" in output
    assert "GPU plan" in output
    assert "Last retrieval" in output
    diag_path = engine.config.reports_dir / "diag.json"
    assert diag_path.is_file()
    content = diag_path.read_text(encoding="utf-8")
    assert "generated_at" in content and "OPENAI_API_KEY" not in content
    assert "Usage: /debug" in output


def test_benchmark_and_generation_eval_commands(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    dispatcher.run("/benchmark")
    dispatcher.run("/evaluate generation 1")
    dispatcher.run("/evaluate bogus")
    output = stream.getvalue()
    assert "Benchmark results (measured on this machine)" in output
    assert "Generation evaluation results" in output
    assert "Keyword coverage" in output
    assert "Usage: /evaluate" in output
    assert list(engine.config.reports_dir.glob("benchmark-*.json"))
    assert list(engine.config.reports_dir.glob("generation-eval-*.json"))


def test_exit_command(engine: HeliosEngine) -> None:
    dispatcher, stream = _dispatcher(engine)
    outcome = dispatcher.run("/exit")
    assert outcome.handled is True and outcome.should_exit is True
    assert "Stopping Helios" in stream.getvalue()


def test_interface_startup_and_loop(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    instance = HeliosEngine(config, hardware=fake_hardware())
    try:
        attach_fake_backend(instance, backend=FakeBackend(reply_parts=["Local ", "answer ", "ready."], port=8090))
        _ingest_with_toy(instance)
        console, stream = _console()
        inputs = iter(["Hello Helios", "/sources", "/version", "/exit"])
        interface = TerminalInterface(instance, console=console, input_func=lambda prompt: next(inputs))
        interface.startup(load_model=False)
        interface.run()
        output = stream.getvalue()
        assert "LiMu Helios 2.1" in output
        assert "SYSTEM STATUS: INITIALIZING" in output
        assert "INFERENCE ENGINE: CHECKING" in output
        assert "GPU: DETECTING" in output
        assert "KNOWLEDGE DATABASE: CHECKING" in output
        assert "MEMORY: INITIALIZING" in output
        assert "MODEL: READY on CPU" in output
        assert "SYSTEM STATUS: READY" in output
        assert "Local answer ready." in output
        assert "Sources for the last response" in output
        assert "Photosynthesis" in output
        assert "LiMu Helios 2.1" in output
    finally:
        instance.close()


def test_interface_without_model_shows_guidance(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    instance = HeliosEngine(config, hardware=fake_hardware())
    try:
        console, stream = _console()
        inputs = iter(["Hello", "/exit"])
        interface = TerminalInterface(instance, console=console, input_func=lambda prompt: next(inputs))
        interface.startup(load_model=False)
        interface.run()
        output = stream.getvalue()
        assert "MODEL: NOT LOADED" in output
        assert "SYSTEM STATUS: READY WITHOUT MODEL" in output
        assert "Cannot answer yet" in output
        assert "download_model.py" in output
    finally:
        instance.close()
