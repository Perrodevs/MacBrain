from __future__ import annotations

from pathlib import Path
import os
import sqlite3
import time

from macbrain.cancellation import check_cancelled


IGNORED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".idea",
    ".vscode", "dist", "build", ".macbrain", "Library", ".Trash",
}

INDEXED_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".json", ".toml",
    ".yaml", ".yml", ".md", ".txt", ".html", ".css", ".scss", ".rs",
    ".go", ".java", ".kt", ".swift", ".c", ".h", ".cpp", ".hpp",
    ".sh", ".sql", ".xml", ".ini", ".cfg",
}


class WorkspaceIndex:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize(self) -> None:
        db = self._connect()
        try:
            with db:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS workspace_files (
                        path TEXT PRIMARY KEY,
                        root TEXT NOT NULL,
                        relative_path TEXT NOT NULL,
                        size INTEGER NOT NULL,
                        mtime_ns INTEGER NOT NULL,
                        suffix TEXT NOT NULL,
                        content TEXT NOT NULL,
                        indexed_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS workspace_root_idx
                        ON workspace_files(root, relative_path);

                    CREATE VIRTUAL TABLE IF NOT EXISTS workspace_fts USING fts5(
                        path UNINDEXED,
                        relative_path,
                        content,
                        tokenize='trigram'
                    );
                    """
                )
        finally:
            db.close()

    def refresh(self, root: Path, max_files: int = 20000) -> dict[str, object]:
        safe_limit = max(100, min(int(max_files), 100000))
        started = time.monotonic()
        seen: set[str] = set()
        indexed = 0
        skipped = 0
        db = self._connect()
        try:
            with db:
                for current, dirs, files in os.walk(root):
                    check_cancelled()
                    dirs[:] = [name for name in dirs if name not in IGNORED_DIRS]
                    for name in files:
                        check_cancelled()
                        path = Path(current) / name
                        if path.is_symlink():
                            skipped += 1
                            continue
                        try:
                            stat = path.stat()
                        except OSError:
                            skipped += 1
                            continue
                        suffix = path.suffix.lower()
                        content = ""
                        if (
                            (suffix in INDEXED_SUFFIXES or name in {"Makefile", "Dockerfile"})
                            and stat.st_size <= 512_000
                        ):
                            try:
                                content = path.read_text(encoding="utf-8")[:200_000]
                            except (OSError, UnicodeDecodeError):
                                content = ""
                        db.execute(
                            """
                            INSERT INTO workspace_files
                                (path, root, relative_path, size, mtime_ns, suffix, content, indexed_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(path) DO UPDATE SET
                                root=excluded.root,
                                relative_path=excluded.relative_path,
                                size=excluded.size,
                                mtime_ns=excluded.mtime_ns,
                                suffix=excluded.suffix,
                                content=excluded.content,
                                indexed_at=excluded.indexed_at
                            """,
                            (
                                str(path), str(root), str(path.relative_to(root)),
                                stat.st_size, stat.st_mtime_ns, suffix, content, time.time(),
                            ),
                        )
                        # Sync FTS5 virtual table
                        db.execute("DELETE FROM workspace_fts WHERE path = ?", (str(path),))
                        db.execute(
                            "INSERT INTO workspace_fts (path, relative_path, content) VALUES (?, ?, ?)",
                            (str(path), str(path.relative_to(root)), content),
                        )
                        seen.add(str(path))
                        indexed += 1
                        if indexed >= safe_limit:
                            break
                    if indexed >= safe_limit:
                        break

                existing = db.execute(
                    "SELECT path FROM workspace_files WHERE root = ?", (str(root),)
                ).fetchall()
                removed = [row["path"] for row in existing if row["path"] not in seen]
                if indexed < safe_limit and removed:
                    db.executemany(
                        "DELETE FROM workspace_files WHERE path = ?",
                        [(path,) for path in removed],
                    )
                    db.executemany(
                        "DELETE FROM workspace_fts WHERE path = ?",
                        [(path,) for path in removed],
                    )
        finally:
            db.close()
        return {
            "root": str(root),
            "indexed_files": indexed,
            "skipped": skipped,
            "removed_stale": len(removed) if indexed < safe_limit else 0,
            "truncated": indexed >= safe_limit,
            "duration_seconds": round(time.monotonic() - started, 3),
        }

    def search(self, query: str, root: Path | None = None, limit: int = 100) -> dict[str, object]:
        clean_query = query.strip()
        if not clean_query:
            return {"query": query, "matches": [], "count": 0}

        safe_limit = max(1, min(int(limit), 500))
        db = self._connect()
        rows = []
        try:
            # Optimized FTS5 trigram search
            escaped_query = f'"{clean_query.replace(chr(34), chr(34) + chr(34))}"'
            sql = """
                SELECT f.path, f.relative_path, f.size, f.suffix, f.content
                FROM workspace_fts fts
                JOIN workspace_files f ON fts.path = f.path
                WHERE workspace_fts MATCH ?
            """
            parameters: list[object] = [escaped_query]
            if root is not None:
                sql += " AND f.root = ?"
                parameters.append(str(root))
            sql += " ORDER BY f.relative_path LIMIT ?"
            parameters.append(safe_limit)
            try:
                rows = db.execute(sql, parameters).fetchall()
            except sqlite3.OperationalError:
                # Graceful fallback to LIKE query if FTS expression fails
                like = f"%{clean_query.lower()}%"
                fallback_sql = """
                    SELECT path, relative_path, size, suffix, content
                    FROM workspace_files
                    WHERE (lower(relative_path) LIKE ? OR lower(content) LIKE ?)
                """
                fallback_params: list[object] = [like, like]
                if root is not None:
                    fallback_sql += " AND root = ?"
                    fallback_params.append(str(root))
                fallback_sql += " ORDER BY relative_path LIMIT ?"
                fallback_params.append(safe_limit)
                rows = db.execute(fallback_sql, fallback_params).fetchall()
        finally:
            db.close()

        matches: list[dict[str, object]] = []
        needle = clean_query.lower()
        for row in rows:
            check_cancelled()
            excerpts: list[dict[str, object]] = []
            for line_number, line in enumerate(row["content"].splitlines(), start=1):
                if needle in line.lower():
                    excerpts.append({"line": line_number, "text": line[:500]})
                    if len(excerpts) >= 3:
                        break
            matches.append({
                "path": row["path"],
                "relative_path": row["relative_path"],
                "size": row["size"],
                "suffix": row["suffix"],
                "matches": excerpts,
            })
        return {"query": query, "matches": matches, "count": len(matches)}
