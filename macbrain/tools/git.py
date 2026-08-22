from __future__ import annotations

from pathlib import Path
import os

from macbrain.config import Settings
from macbrain.models import Tool, ToolResult
from macbrain.safety import resolve_allowed_path
from macbrain.subprocess_utils import run_command


IGNORED_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "Library",
    ".Trash",
}


def _git(
    repo: Path,
    args: list[str],
    settings: Settings,
    *,
    timeout: int = 20,
) -> ToolResult:
    command = ["git", "-C", str(repo), *args]
    result = run_command(
        command,
        timeout=timeout,
        max_output_chars=settings.max_output_chars,
    )
    if result.returncode != 0:
        return ToolResult(False, None, result.stderr or result.stdout)
    return ToolResult(True, result.stdout)


def _ensure_repo(path: str, settings: Settings) -> Path:
    repo = resolve_allowed_path(path, settings.allowed_roots)
    result = run_command(
        ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
        timeout=8,
        max_output_chars=2000,
    )
    if result.returncode != 0:
        raise ValueError(f"No es un repositorio Git: {repo}")
    top = Path(result.stdout).resolve()
    return resolve_allowed_path(str(top), settings.allowed_roots)


def _discover_repositories(
    roots: list[Path],
    *,
    max_depth: int,
    limit: int,
) -> list[Path]:
    repos: list[Path] = []

    for base in roots:
        if not base.exists():
            continue

        for current, dirs, _files in os.walk(base):
            current_path = Path(current)
            depth = len(current_path.relative_to(base).parts)

            if ".git" in dirs:
                repos.append(current_path)
                dirs.remove(".git")
                if len(repos) >= limit:
                    return repos

            dirs[:] = [
                d for d in dirs
                if d not in IGNORED_DIRS and depth < max_depth
            ]

    return repos


def make_git_tools(settings: Settings) -> list[Tool]:
    def list_git_repositories(
        root: str | None = None,
        max_depth: int = 5,
        limit: int = 100,
    ) -> ToolResult:
        safe_depth = max(1, min(int(max_depth), 10))
        safe_limit = max(1, min(int(limit), 300))

        roots = (
            [resolve_allowed_path(root, settings.allowed_roots)]
            if root
            else [r for r in settings.allowed_roots if r.exists()]
        )

        repos = _discover_repositories(
            roots,
            max_depth=safe_depth,
            limit=safe_limit,
        )
        return ToolResult(
            True,
            {"repositories": [str(repo) for repo in repos], "count": len(repos)},
        )

    def git_status(path: str) -> ToolResult:
        repo = _ensure_repo(path, settings)
        result = _git(
            repo,
            ["status", "--porcelain=v1", "--branch"],
            settings,
        )
        if not result.ok:
            return result

        lines = str(result.output).splitlines()
        branch = lines[0] if lines else ""
        changes = lines[1:] if len(lines) > 1 else []

        return ToolResult(
            True,
            {
                "repository": str(repo),
                "branch": branch,
                "clean": len(changes) == 0,
                "changes": changes,
                "change_count": len(changes),
            },
        )

    def git_diff(
        path: str,
        staged: bool = False,
        stat_only: bool = False,
    ) -> ToolResult:
        repo = _ensure_repo(path, settings)
        args = ["diff"]
        if staged:
            args.append("--cached")
        if stat_only:
            args.append("--stat")
        args.extend(["--no-ext-diff", "--"])
        result = _git(repo, args, settings)
        if not result.ok:
            return result
        return ToolResult(
            True,
            {
                "repository": str(repo),
                "staged": bool(staged),
                "stat_only": bool(stat_only),
                "diff": result.output or "(sin diferencias)",
            },
        )

    def git_log(path: str, limit: int = 10) -> ToolResult:
        repo = _ensure_repo(path, settings)
        safe_limit = max(1, min(int(limit), 50))
        result = _git(
            repo,
            [
                "log",
                f"-{safe_limit}",
                "--date=short",
                "--pretty=format:%h%x09%ad%x09%an%x09%s",
            ],
            settings,
        )
        if not result.ok:
            return result
        return ToolResult(
            True,
            {
                "repository": str(repo),
                "commits": str(result.output).splitlines(),
            },
        )

    def scan_git_changes(
        root: str | None = None,
        max_depth: int = 5,
        limit: int = 100,
    ) -> ToolResult:
        safe_depth = max(1, min(int(max_depth), 10))
        safe_limit = max(1, min(int(limit), 300))

        roots = (
            [resolve_allowed_path(root, settings.allowed_roots)]
            if root
            else [r for r in settings.allowed_roots if r.exists()]
        )

        repos = _discover_repositories(
            roots,
            max_depth=safe_depth,
            limit=safe_limit,
        )

        changed: list[dict[str, object]] = []
        clean_count = 0
        errors: list[dict[str, str]] = []

        for repo in repos:
            result = run_command(
                ["git", "-C", str(repo), "status", "--porcelain=v1", "--branch"],
                timeout=10,
                max_output_chars=settings.max_output_chars,
            )
            if result.returncode != 0:
                errors.append({"repository": str(repo), "error": result.stderr})
                continue

            lines = result.stdout.splitlines()
            branch = lines[0] if lines else ""
            changes = lines[1:] if len(lines) > 1 else []

            if changes:
                changed.append(
                    {
                        "repository": str(repo),
                        "branch": branch,
                        "change_count": len(changes),
                        "changes": changes,
                    }
                )
            else:
                clean_count += 1

        return ToolResult(
            True,
            {
                "repositories_scanned": len(repos),
                "changed_repositories": changed,
                "changed_count": len(changed),
                "clean_count": clean_count,
                "errors": errors,
            },
        )

    return [
        Tool(
            name="list_git_repositories",
            description="Encuentra repositorios Git locales dentro de rutas permitidas.",
            parameters={
                "type": "object",
                "properties": {
                    "root": {"type": ["string", "null"]},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 10},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 300},
                },
            },
            handler=list_git_repositories,
        ),
        Tool(
            name="git_status",
            description="Lee rama y archivos modificados de un repositorio local.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=git_status,
        ),
        Tool(
            name="git_diff",
            description="Lee el diff de un repositorio sin modificarlo.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "staged": {"type": "boolean"},
                    "stat_only": {"type": "boolean"},
                },
                "required": ["path"],
            },
            handler=git_diff,
        ),
        Tool(
            name="git_log",
            description="Muestra commits recientes de un repositorio local.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["path"],
            },
            handler=git_log,
        ),
        Tool(
            name="scan_git_changes",
            description="Escanea repositorios locales y devuelve solo los que tienen cambios.",
            parameters={
                "type": "object",
                "properties": {
                    "root": {"type": ["string", "null"]},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 10},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 300},
                },
            },
            handler=scan_git_changes,
            examples=["Qué proyectos tienen cambios", "Busca cambios en mis repositorios"],
        ),
    ]
