"""Unit tests for the local conversation memory store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from core.memory import MemoryError, MemoryStore


@pytest.fixture
def store(tmp_path: Path):
    memory = MemoryStore(tmp_path / "memory.db")
    yield memory
    memory.close()


def test_sessions_messages_and_automatic_title(store: MemoryStore) -> None:
    session_id = store.create_session()
    first_user = "Explain photosynthesis in two sentences, please."
    store.add_message(session_id, "user", first_user)
    store.add_message(session_id, "assistant", "Plants convert light into chemical energy. They release oxygen.")
    session = store.get_session(session_id)
    assert session is not None
    assert session["title"] == first_user
    messages = store.get_messages(session_id)
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["sources"] == []
    assert store.message_count(session_id) == 2
    limited = store.get_messages(session_id, limit=1)
    assert len(limited) == 1
    assert limited[0]["role"] == "assistant"


def test_invalid_role_and_empty_content_are_rejected(store: MemoryStore) -> None:
    session_id = store.create_session()
    with pytest.raises(MemoryError):
        store.add_message(session_id, "system", "not allowed")
    with pytest.raises(MemoryError):
        store.add_message(session_id, "user", "   ")
    with pytest.raises(MemoryError):
        store.add_message("missing-session", "user", "hello")


def test_sources_are_stored_and_exported(store: MemoryStore) -> None:
    session_id = store.create_session("Sources")
    sources = [{"citation_id": "S1", "title": "Seed note", "url": "local://seed", "license": "CC0-1.0"}]
    store.add_message(session_id, "assistant", "Plants release oxygen [S1].", sources=sources)
    messages = store.get_messages(session_id)
    assert messages[0]["sources"] == sources
    markdown = store.export_session(session_id, "markdown")
    assert "# Sources" in markdown
    assert "[S1] Seed note" in markdown
    payload = json.loads(store.export_session(session_id, "json"))
    assert payload["messages"][0]["sources"][0]["citation_id"] == "S1"
    with pytest.raises(MemoryError):
        store.export_session("unknown", "markdown")


def test_search_is_literal_and_case_insensitive(store: MemoryStore) -> None:
    session_id = store.create_session()
    store.add_message(session_id, "user", "The Roman Republic began traditionally in 509 BCE.")
    store.add_message(session_id, "assistant", "100% of test_terms are escaped safely.")
    assert len(store.search("roman republic")) == 1
    assert len(store.search("100%")) == 1
    assert len(store.search("test_terms")) == 1
    assert store.search("%") == [] or all("%" in item["content"] for item in store.search("%"))
    assert store.search("   ") == []


def test_preferences_crud(store: MemoryStore) -> None:
    assert store.list_preferences() == {}
    store.set_preference("style", "short answers")
    store.set_preference("style", "concise answers")
    assert store.get_preference("style") == "concise answers"
    assert store.list_preferences() == {"style": "concise answers"}
    assert store.delete_preference("style") is True
    assert store.delete_preference("style") is False
    assert store.get_preference("style") is None
    with pytest.raises(MemoryError):
        store.set_preference("", "x")


def test_clear_session_and_clear_all(store: MemoryStore) -> None:
    first = store.create_session("First")
    second = store.create_session("Second")
    store.add_message(first, "user", "One message")
    store.add_message(second, "user", "Another message")
    store.set_preference("language", "en")
    assert store.clear_session(first) == 1
    assert store.message_count(first) == 0
    assert store.get_session(first)["title"] == "New conversation"
    store.clear_all()
    assert store.stats()["sessions"] == 0
    assert store.stats()["messages"] == 0
    assert store.list_preferences() == {"language": "en"}
    store.clear_all(include_preferences=True)
    assert store.list_preferences() == {}


def test_export_import_round_trip(store: MemoryStore) -> None:
    original = store.create_session("Round trip")
    store.add_message(original, "user", "Hello")
    store.add_message(original, "assistant", "Hi there [S1].", sources=[{"citation_id": "S1", "title": "T"}])
    payload = store.export_session(original, "json")
    imported_id = store.import_session(payload)
    assert imported_id != original
    imported = store.get_messages(imported_id)
    assert [(item["role"], item["content"]) for item in imported] == [
        ("user", "Hello"),
        ("assistant", "Hi there [S1]."),
    ]
    assert imported[1]["sources"][0]["title"] == "T"
    with pytest.raises(MemoryError):
        store.import_session("not-json")
    with pytest.raises(MemoryError):
        store.import_session({"messages": "wrong"})
    empty_id = store.import_session({"messages": [{"role": "tool", "content": "bad"}]})
    assert store.message_count(empty_id) == 0


def test_backup_and_restore_round_trip(store: MemoryStore, tmp_path: Path) -> None:
    session_id = store.create_session("Backup test")
    store.add_message(session_id, "user", "Important local fact: 7420.")
    store.add_message(session_id, "assistant", "Noted.")
    store.set_preference("theme", "plain")
    backup_path = store.backup(tmp_path / "backups")
    assert backup_path.is_file()
    check = sqlite3.connect(backup_path)
    assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert check.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
    check.close()

    store.add_message(session_id, "user", "This message came after the backup.")
    result = store.restore(backup_path)
    assert result["sessions"] == 1
    assert result["messages"] == 2
    assert store.message_count(session_id) == 2
    assert store.get_preference("theme") == "plain"


def test_restore_rejects_missing_or_invalid_backup(store: MemoryStore, tmp_path: Path) -> None:
    with pytest.raises(MemoryError, match="not found"):
        store.restore(tmp_path / "missing.db")
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a sqlite database")
    with pytest.raises(MemoryError):
        store.restore(bad)
    wrong = tmp_path / "wrong.db"
    connection = sqlite3.connect(wrong)
    connection.execute("CREATE TABLE other (id INTEGER)")
    connection.commit()
    connection.close()
    with pytest.raises(MemoryError, match="does not contain"):
        store.restore(wrong)
