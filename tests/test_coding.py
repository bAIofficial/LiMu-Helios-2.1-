"""Tests for the Helios code assistant: extraction, saving, running and repair."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

from core.coding import CodeAssistant, extension_for, extract_code
from core.engine import HeliosEngine
from core.inference import GenerationMetrics
from terminal.commands import CommandDispatcher
from terminal.formatting import make_console
from tests.conftest import FakeBackend, attach_fake_backend, fake_hardware, make_test_config


class ScriptedBackend(FakeBackend):
    """Returns one scripted reply per chat_stream call."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__()
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def chat_stream(self, messages: list[dict[str, str]], params: dict[str, Any]):
        self.calls.append({"messages": [dict(message) for message in messages], "params": dict(params)})
        if not self.replies:
            raise AssertionError("No scripted reply left")
        reply = self.replies.pop(0)
        yield reply
        self.last_metrics = GenerationMetrics(
            prompt_tokens=10,
            completion_tokens=len(reply.split()),
            seconds=0.2,
            tokens_per_second=50.0,
            token_source="chunks",
        )


def _engine(tmp_path: Path, replies: list[str]) -> tuple[HeliosEngine, ScriptedBackend]:
    config = make_test_config(tmp_path)
    engine = HeliosEngine(config, hardware=fake_hardware())
    backend = ScriptedBackend(replies)
    attach_fake_backend(engine, backend)
    return engine, backend


def _console() -> tuple[object, StringIO]:
    stream = StringIO()
    return make_console(color=False, file=stream, width=200), stream


def test_extract_code_handles_fences_and_plain_text() -> None:
    language, code = extract_code("Here:\n```python\nprint(1)\n```\nRun it.")
    assert language == "python"
    assert code == "print(1)\n"
    language, code = extract_code("```\nprint(2)\n```")
    assert language == ""
    assert code == "print(2)\n"
    language, code = extract_code("print(3)")
    assert language == ""
    assert code == "print(3)\n"
    assert extension_for("Python") == "py"
    assert extension_for("javascript") == "js"


def test_code_assistant_saves_and_runs_python(tmp_path: Path) -> None:
    engine, backend = _engine(tmp_path, ["```python\nprint('hello from Helios Code')\n```\nRun with python."])
    try:
        assistant = CodeAssistant(engine)
        result = assistant.create("print a greeting")
        assert result.language == "python"
        assert result.path is not None and result.path.is_file()
        assert result.path.parent == engine.config.data_dir / "code"
        assert "hello from Helios Code" in result.path.read_text(encoding="utf-8")
        assert "fenced code block" in backend.calls[0]["messages"][0]["content"]
        finished = assistant.run_and_repair(result)
        assert finished.run is not None
        assert finished.run.exit_code == 0
        assert "hello from Helios Code" in finished.run.output
        assert finished.attempts == 1
        assert assistant.list_files() == [result.path]
    finally:
        engine.close()


def test_code_assistant_repairs_failed_run(tmp_path: Path) -> None:
    engine, backend = _engine(
        tmp_path,
        [
            "```python\nprint('start')\nraise ValueError('broken on purpose')\n```",
            "```python\nprint('fixed and working')\n```",
        ],
    )
    try:
        assistant = CodeAssistant(engine)
        result = assistant.create("print a message")
        finished = assistant.run_and_repair(result)
        assert finished.attempts == 2
        assert len(finished.repair_notes) == 1
        assert finished.run is not None
        assert finished.run.exit_code == 0
        assert "fixed and working" in finished.run.output
        assert finished.path is not None
        assert "fixed and working" in finished.path.read_text(encoding="utf-8")
        repair_prompt = backend.calls[1]["messages"][-1]["content"]
        assert "broken on purpose" in repair_prompt
        assert backend.calls[1]["params"]["temperature"] <= 0.3
    finally:
        engine.close()


def test_code_command_generates_runs_and_lists(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, ["```python\nprint('7 * 6 =', 7 * 6)\n```"])
    try:
        console, stream = _console()
        answers = iter(["y"])
        dispatcher = CommandDispatcher(engine, console, input_func=lambda prompt: next(answers))
        dispatcher.run("/code print the product of 7 and 6")
        output = stream.getvalue()
        assert "Helios Code:" in output
        assert "Saved:" in output
        assert "Run result: passed" in output
        assert "7 * 6 = 42" in output
        files = CodeAssistant(engine).list_files()
        assert len(files) == 1
        dispatcher.run("/code list")
        assert files[0].name in stream.getvalue()
        dispatcher.run(f"/code run {files[0].name}")
        assert stream.getvalue().count("7 * 6 = 42") >= 2
    finally:
        engine.close()


def test_code_command_does_not_run_without_confirmation(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, ["```python\nprint('should not run')\n```"])
    try:
        console, stream = _console()
        answers = iter(["n"])
        dispatcher = CommandDispatcher(engine, console, input_func=lambda prompt: next(answers))
        dispatcher.run("/code print a line")
        output = stream.getvalue()
        assert "Not run." in output
        assert "Run result:" not in output
    finally:
        engine.close()


def test_code_command_usage_and_missing_model(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    engine = HeliosEngine(config, hardware=fake_hardware())
    try:
        console, stream = _console()
        dispatcher = CommandDispatcher(engine, console, input_func=lambda prompt: "")
        dispatcher.run("/code")
        dispatcher.run("/code list")
        dispatcher.run("/code run missing.py")
        dispatcher.run("/code write hello")
        output = stream.getvalue()
        assert "Usage: /code" in output
        assert "No code files saved yet" in output
        assert "Code file not found" in output
        assert "No language model is loaded" in output
    finally:
        engine.close()
