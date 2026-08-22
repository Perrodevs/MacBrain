from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
import uuid

from macbrain.safety import resolve_allowed_path


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


@dataclass(frozen=True)
class Checkpoint:
    id: str
    session_id: str
    path: str
    operation: str
    existed: bool
    created_at: str


class CheckpointStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._session_id = "global"
        self._initialize()

    def set_session(self, session_id: str) -> None:
        self._session_id = session_id.strip() or "global"

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path, timeout=10, factory=_ClosingConnection
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    existed INTEGER NOT NULL,
                    previous_content BLOB,
                    created_at TEXT NOT NULL,
                    restored INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def save(self, path: Path, operation: str) -> Checkpoint:
        existed = path.exists()
        previous_content = path.read_bytes() if existed and path.is_file() else None
        checkpoint_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._connect() as db:
            db.execute(
                """
                INSERT INTO checkpoints
                    (id, session_id, path, operation, existed, previous_content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    self._session_id,
                    str(path),
                    operation,
                    1 if existed else 0,
                    previous_content,
                    created_at,
                ),
            )
        return Checkpoint(
            checkpoint_id,
            self._session_id,
            str(path),
            operation,
            existed,
            created_at,
        )

    def restore_last(self, allowed_roots: tuple[Path, ...]) -> dict[str, object]:
        with self._lock, self._connect() as db:
            row = db.execute(
                """
                SELECT * FROM checkpoints
                WHERE session_id = ? AND restored = 0
                ORDER BY rowid DESC LIMIT 1
                """,
                (self._session_id,),
            ).fetchone()
            if row is None:
                return {"restored": False, "reason": "No hay cambios para deshacer."}

            path = resolve_allowed_path(row["path"], allowed_roots, must_exist=False)
            if bool(row["existed"]):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(row["previous_content"] or b"")
                action = "restored"
            else:
                if path.exists() and path.is_file():
                    path.unlink()
                action = "removed_created_file"

            db.execute(
                "UPDATE checkpoints SET restored = 1 WHERE id = ?", (row["id"],)
            )
        return {
            "restored": True,
            "checkpoint_id": row["id"],
            "path": str(path),
            "action": action,
            "operation": row["operation"],
        }

    def recent(self, limit: int = 10) -> list[Checkpoint]:
        with self._lock, self._connect() as db:
            rows = db.execute(
                """
                SELECT * FROM checkpoints WHERE session_id = ?
                ORDER BY rowid DESC LIMIT ?
                """,
                (self._session_id, max(1, min(int(limit), 100))),
            ).fetchall()
        return [
            Checkpoint(
                row["id"],
                row["session_id"],
                row["path"],
                row["operation"],
                bool(row["existed"]),
                row["created_at"],
            )
            for row in rows
        ]
