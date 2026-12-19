"""Tests for Low / Efficient / Max profiles and the main terminal menu."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest

from core.configuration import PROJECT_ROOT, ConfigError, load_config
from core.engine import HeliosEngine
from core.profiles import apply_profile, saved_profile_id
from terminal.commands import CommandDispatcher
from terminal.formatting import make_console
from terminal.interface import TerminalInterface
from tests.conftest import FakeBackend, attach_fake_backend, fake_hardware, make_test_config


def _console() -> tuple[object, StringIO]:
    stream = StringIO()
    return make_console(color=False, file=stream, width=200), stream


def test_profile_presets_apply_settings(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    assert config.profile == "efficient"
    low = apply_profile(config, "low")
    assert low.name == "Low"
    assert config.model.context_length == 2048
    assert config.generation.max_tokens == 512
    assert config.retrieval.top_k == 3
    assert config.memory.max_history_messages == 6
    assert saved_profile_id(config.state_file) == "low"

    apply_profile(config, "max")
    assert config.profile == "max"
    assert config.model.context_length == 8192
    assert config.generation.max_tokens == 2048
    assert config.retrieval.top_k == 8
    assert saved_profile_id(config.state_file) == "max"

    apply_profile(config, "efficient")
    assert config.profile == "efficient"
    assert config.model.context_length == 4096
    assert config.generation.max_tokens == 1024
    assert saved_profile_id(config.state_file) == "efficient"


def test_unknown_profile_is_rejected(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    with pytest.raises(ValueError, match="Unknown profile"):
        apply_profile(config, "turbo")
    text = (PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("profile: efficient", "profile: turbo", 1), encoding="utf-8")
    with pytest.raises(ConfigError, match="profile must be"):
        load_config(bad, root=PROJECT_ROOT, use_env=False)


def test_profile_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELIOS_PROFILE", "low")
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=PROJECT_ROOT, use_env=False)
    assert config.profile == "low"
    assert config.model.context_length == 2048
    assert config.generation.max_tokens == 512


def test_profile_command_switches_without_loaded_model(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    engine = HeliosEngine(config, hardware=fake_hardware())
    try:
        console, stream = _console()
        dispatcher = CommandDispatcher(engine, console, input_func=lambda prompt: "")
        dispatcher.run("/profile")
        output = stream.getvalue()
        assert "Active profile: Efficient" in output
        for name in ("Low", "Efficient", "Max"):
            assert name in output
        dispatcher.run("/profile low")
        assert engine.config.profile == "low"
        assert engine.config.model.context_length == 2048
        assert saved_profile_id(config.state_file) == "low"
        assert "Profile set to Low" in stream.getvalue()
        dispatcher.run("/profile max")
        assert engine.config.profile == "max"
        dispatcher.run("/profile ultra")
        assert "Unknown profile" in stream.getvalue()
    finally:
        engine.close()


def test_profile_switch_reloads_loaded_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_test_config(tmp_path)
    engine = HeliosEngine(config, hardware=fake_hardware())
    try:
        fake = attach_fake_backend(engine)
        calls: list[str | None] = []

        def fake_load(model_id: str | None = None) -> bool:
            calls.append(model_id)
            fake.load()
            engine.backend = fake
            engine.current_model_id = "fake-model"
            return True

        monkeypatch.setattr(engine, "load_model", fake_load)
        console, stream = _console()
        dispatcher = CommandDispatcher(engine, console, input_func=lambda prompt: "")
        dispatcher.run("/profile max")
        assert calls == [None]
        assert "Model reloaded with the Max profile" in stream.getvalue()
    finally:
        engine.close()


def test_main_menu_chat_code_profile_and_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_test_config(tmp_path)
    engine = HeliosEngine(config, hardware=fake_hardware())
    try:
        fake = FakeBackend(reply_parts=["Local ", "answer ", "ready."])
        attach_fake_backend(engine, fake)

        def fake_load(model_id: str | None = None) -> bool:
            fake.load()
            engine.backend = fake
            engine.current_model_id = "fake-model"
            return True

        monkeypatch.setattr(engine, "load_model", fake_load)
        console, stream = _console()
        inputs = iter(["9", "3", "1", "Hello Helios", "/menu", "2", "/code list", "/exit"])
        interface = TerminalInterface(engine, console=console, input_func=lambda prompt: next(inputs))
        interface.startup(load_model=False)
        interface.run_menu()
        output = stream.getvalue()
        assert "Main menu" in output
        for label in ("Chat", "Code", "Low", "Efficient", "Max", "Exit"):
            assert label in output
        assert "Unknown option" in output
        assert "Profile set to Low" in output
        assert "Local answer ready." in output
        assert "No code files saved yet" in output
    finally:
        engine.close()
