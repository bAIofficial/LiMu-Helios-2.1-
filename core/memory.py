"""Local SQLite conversation memory, preferences, export and backup."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.logging import get_logger

log = get_logger("memory")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MemoryError(RuntimeError):
    """Raised for invalid memory operations or unusable backups."""


class MemoryStore:
    """Stores sessions, messages and preferences in one local SQLite file."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                sources_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(self, title: str = "New conversation") -> str:
        session_id = uuid.uuid4().hex[:12]
        now = _now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, title.strip()[:100] or "New conversation", now, now),
            )
            self._conn.commit()
        return session_id

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                FROM sessions s
                ORDER BY s.updated_at DESC, s.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> int:
        if role not in {"user", "assistant"}:
            raise MemoryError("Message role must be 'user' or 'assistant'.")
        if not isinstance(content, str) or not content.strip():
            raise MemoryError("Message content must not be empty.")
        now = _now()
        sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
        with self._lock:
            session = self._conn.execute("SELECT title FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None:
                raise MemoryError(f"Unknown session: {session_id}")
            cursor = self._conn.execute(
                "INSERT INTO messages(session_id, role, content, created_at, sources_json) VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, now, sources_json),
            )
            title = str(session["title"])
            if role == "user" and title == "New conversation":
                compact = " ".join(content.split())
                title = compact[:60] + ("..." if len(compact) > 60 else "")
            self._conn.execute(
                "UPDATE sessions SET updated_at = ?, title = ? WHERE id = ?",
                (now, title or "New conversation", session_id),
            )
            self._conn.commit()
            return int(cursor.lastrowid or 0)

    def get_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if limit is not None and limit >= 0:
                rows = self._conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                    ) ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC", (session_id,)
                ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            raw_sources = item.pop("sources_json", None)
            item["sources"] = json.loads(raw_sources) if raw_sources else []
            messages.append(item)
        return messages

    def message_count(self, session_id: str | None = None) -> int:
        with self._lock:
            if session_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM messages WHERE session_id = ?", (session_id,)
                ).fetchone()
        return int(row["n"]) if row else 0

    def clear_session(self, session_id: str) -> int:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute(
                "UPDATE sessions SET title = 'New conversation', updated_at = ? WHERE id = ?", (_now(), session_id)
            )
            self._conn.commit()
            return int(cursor.rowcount)

    def clear_all(self, include_preferences: bool = False) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages")
            self._conn.execute("DELETE FROM sessions")
            if include_preferences:
                self._conn.execute("DELETE FROM preferences")
            self._conn.commit()

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.id, m.session_id, s.title AS session_title, m.role, m.content, m.created_at
                FROM messages m JOIN sessions s ON s.id = m.session_id
                WHERE m.content LIKE ? ESCAPE '\\' COLLATE NOCASE
                ORDER BY m.id DESC LIMIT ?
                """,
                (f"%{escaped}%", limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_preference(self, key: str, value: str) -> None:
        key = key.strip()
        if not key:
            raise MemoryError("Preference key must not be empty.")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO preferences(key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, _now()),
            )
            self._conn.commit()

    def get_preference(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM preferences WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def delete_preference(self, key: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM preferences WHERE key = ?", (key,))
            self._conn.commit()
            return cursor.rowcount > 0

    def list_preferences(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM preferences ORDER BY key").fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            sessions = int(self._conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()["n"])
            messages = int(self._conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"])
            preferences = int(self._conn.execute("SELECT COUNT(*) AS n FROM preferences").fetchone()["n"])
        size = 0
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(self.db_path) + suffix)
            if path.is_file():
                size += path.stat().st_size
        return {
            "sessions": sessions,
            "messages": messages,
            "preferences": preferences,
            "db_path": str(self.db_path),
            "db_size_bytes": size,
        }

    def export_session(self, session_id: str, fmt: str = "markdown") -> str:
        session = self.get_session(session_id)
        if session is None:
            raise MemoryError(f"Unknown session: {session_id}")
        messages = self.get_messages(session_id)
        if fmt == "json":
            return json.dumps(
                {"format": "limu-helios-conversation", "version": 1, "session": session, "messages": messages},
                ensure_ascii=False,
                indent=2,
            )
        if fmt != "markdown":
            raise MemoryError("Export format must be 'markdown' or 'json'.")
        lines = [f"# {session['title']}", "", f"- Session: `{session_id}`", f"- Created: {session['created_at']}", ""]
        for message in messages:
            heading = "User" if message["role"] == "user" else "Helios"
            lines.extend([f"## {heading}", "", message["content"], ""])
            for index, source in enumerate(message.get("sources") or [], start=1):
                title = source.get("title", "Untitled source")
                url = source.get("url") or "local document"
                lines.append(f"- [S{index}] {title} - {url}")
            if message.get("sources"):
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def import_session(self, payload: str | dict[str, Any]) -> str:
        try:
            data = json.loads(payload) if isinstance(payload, str) else payload
        except json.JSONDecodeError as exc:
            raise MemoryError(f"Import file is not valid JSON: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
            raise MemoryError("Import data must be JSON with a 'messages' list.")
        raw_messages = data["messages"]
        if len(raw_messages) > 100_000:
            raise MemoryError("Import contains too many messages.")
        raw_session = data.get("session")
        session_info: dict[str, Any] = raw_session if isinstance(raw_session, dict) else {}
        title = str(session_info.get("title") or data.get("title") or "Imported conversation")[:100]
        session_id = self.create_session(title)
        imported = 0
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
                continue
            sources = item.get("sources") if isinstance(item.get("sources"), list) else None
            self.add_message(session_id, role, content, sources=sources[:20] if sources else None)
            imported += 1
        if imported == 0:
            self.clear_session(session_id)
        return session_id

    def backup(self, destination_dir: Path | None = None) -> Path:
        target_dir = destination_dir or (self.db_path.parent / "backups")
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        target = target_dir / f"memory-{stamp}.db"
        with self._lock:
            destination = sqlite3.connect(str(target))
            try:
                self._conn.backup(destination)
                check = destination.execute("PRAGMA integrity_check").fetchone()
                if not check or check[0] != "ok":
                    raise MemoryError(f"Backup integrity check failed: {check}")
            finally:
                destination.close()
        log.info("Memory backup written: %s", target)
        return target

    def restore(self, backup_path: Path) -> dict[str, Any]:
        path = Path(backup_path)
        if not path.is_file():
            raise MemoryError(f"Backup file not found: {path}")
        try:
            source = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        except sqlite3.Error as exc:
            raise MemoryError(f"Cannot open backup: {exc}") from exc
        try:
            check = source.execute("PRAGMA integrity_check").fetchone()
            if not check or check[0] != "ok":
                raise MemoryError("Backup failed SQLite integrity check.")
            tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if not {"sessions", "messages"}.issubset(tables):
                raise MemoryError("Backup does not contain a Helios memory database.")
            with self._lock:
                source.backup(self._conn)
                self._conn.execute("PRAGMA foreign_keys = ON")
                self._init_schema()
                sessions = int(self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
                messages = int(self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
        except sqlite3.Error as exc:
            raise MemoryError(f"Restore failed: {exc}") from exc
        finally:
            source.close()
        log.info("Memory restored from %s (%s sessions, %s messages)", path, sessions, messages)
        return {"sessions": sessions, "messages": messages, "source": str(path)}
