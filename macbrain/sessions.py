from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


@dataclass(frozen=True)
class SessionRecord:
    id: str
    title: str
    cwd: str
    summary: str
    created_at: str
    updated_at: str


@dataclass
class SessionContext:
    store: "SessionStore"
    session_id: str

    def switch(self, session_id: str) -> None:
        self.store.get(session_id)
        self.session_id = session_id


class SessionStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path, timeout=10, factory=_ClosingConnection
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    summary_message_id INTEGER NOT NULL DEFAULT 0,
                    pending_json TEXT,
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_session_idx
                    ON messages(session_id, id);
                """
            )
            columns = {
                row["name"] for row in db.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "summary_message_id" not in columns:
                db.execute(
                    "ALTER TABLE sessions ADD COLUMN summary_message_id INTEGER NOT NULL DEFAULT 0"
                )

    def create(self, cwd: Path, title: str = "Nueva sesión") -> SessionRecord:
        session_id = uuid.uuid4().hex[:12]
        timestamp = _now()
        with self._lock, self._connect() as db:
            db.execute(
                """
                INSERT INTO sessions
                    (id, title, cwd, summary, created_at, updated_at)
                VALUES (?, ?, ?, '', ?, ?)
                """,
                (session_id, title.strip() or "Nueva sesión", str(cwd), timestamp, timestamp),
            )
        return self.get(session_id)

    def get(self, session_id: str) -> SessionRecord:
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"No existe la sesión {session_id}.")
        return _session_from_row(row)

    def latest(self) -> SessionRecord | None:
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        return _session_from_row(row) if row is not None else None

    def list(self, limit: int = 20) -> list[SessionRecord]:
        safe_limit = max(1, min(int(limit), 100))
        with self._lock, self._connect() as db:
            rows = db.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [_session_from_row(row) for row in rows]

    def append_message(self, session_id: str, role: str, content: str) -> None:
        timestamp = _now()
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, timestamp),
            )
            db.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (timestamp, session_id),
            )
            if role == "user":
                row = db.execute(
                    "SELECT title FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
                if row is not None and row["title"] == "Nueva sesión":
                    title = " ".join(content.strip().split())[:72] or "Nueva sesión"
                    db.execute(
                        "UPDATE sessions SET title = ? WHERE id = ?",
                        (title, session_id),
                    )

    def load_messages(self, session_id: str, limit: int = 100) -> list[dict[str, str]]:
        safe_limit = max(1, min(int(limit), 10000))
        with self._lock, self._connect() as db:
            rows = db.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content FROM messages
                    WHERE session_id = ? ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, safe_limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def load_context_messages(
        self, session_id: str, limit: int = 10000
    ) -> list[dict[str, str]]:
        safe_limit = max(1, min(int(limit), 10000))
        with self._lock, self._connect() as db:
            session = db.execute(
                "SELECT summary_message_id FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if session is None:
                raise ValueError(f"No existe la sesión {session_id}.")
            rows = db.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content FROM messages
                    WHERE session_id = ? AND id > ?
                    ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, int(session["summary_message_id"]), safe_limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def get_first_user_message(self, session_id: str) -> dict[str, str] | None:
        with self._lock, self._connect() as db:
            row = db.execute(
                """
                SELECT role, content FROM messages
                WHERE session_id = ? AND role = 'user'
                ORDER BY id ASC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        if row is not None:
            return {"role": row["role"], "content": row["content"]}
        return None

    def set_summary(
        self,
        session_id: str,
        summary: str,
        *,
        keep_recent: int = 0,
    ) -> None:
        safe_keep = max(0, int(keep_recent))
        with self._lock, self._connect() as db:
            boundary = db.execute(
                """
                SELECT id FROM messages WHERE session_id = ?
                ORDER BY id DESC LIMIT 1 OFFSET ?
                """,
                (session_id, safe_keep),
            ).fetchone()
            summary_message_id = int(boundary["id"]) if boundary is not None else 0
            db.execute(
                """
                UPDATE sessions
                SET summary = ?, summary_message_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (summary.strip(), summary_message_id, _now(), session_id),
            )

    def set_cwd(self, session_id: str, cwd: Path) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                "UPDATE sessions SET cwd = ?, updated_at = ? WHERE id = ?",
                (str(cwd), _now(), session_id),
            )

    def set_title(self, session_id: str, title: str) -> str:
        clean_title = " ".join(title.strip().split())[:72]
        if not clean_title:
            raise ValueError("El título no puede estar vacío.")
        with self._lock, self._connect() as db:
            db.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, _now(), session_id),
            )
        return clean_title

    def get_summary(self, session_id: str) -> str:
        return self.get(session_id).summary

    def set_pending(self, session_id: str, pending: dict[str, Any] | None) -> None:
        value = json.dumps(pending, ensure_ascii=False) if pending is not None else None
        with self._lock, self._connect() as db:
            db.execute(
                "UPDATE sessions SET pending_json = ?, updated_at = ? WHERE id = ?",
                (value, _now(), session_id),
            )

    def get_pending(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT pending_json FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None or not row["pending_json"]:
            return None
        try:
            value = json.loads(row["pending_json"])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def set_plan(self, session_id: str, items: list[dict[str, str]]) -> None:
        payload = json.dumps(items, ensure_ascii=False)
        with self._lock, self._connect() as db:
            db.execute(
                "UPDATE sessions SET plan_json = ?, updated_at = ? WHERE id = ?",
                (payload, _now(), session_id),
            )

    def get_plan(self, session_id: str) -> list[dict[str, str]]:
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT plan_json FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return []
        try:
            value = json.loads(row["plan_json"])
        except json.JSONDecodeError:
            return []
        return value if isinstance(value, list) else []


def _session_from_row(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        id=row["id"],
        title=row["title"],
        cwd=row["cwd"],
        summary=row["summary"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
