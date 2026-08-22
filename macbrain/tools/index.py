from __future__ import annotations

from pathlib import Path

from macbrain.config import Settings
from macbrain.indexing import WorkspaceIndex
from macbrain.models import Tool, ToolResult, ToolRisk
from macbrain.safety import resolve_allowed_path


def make_index_tools(settings: Settings, index: WorkspaceIndex) -> list[Tool]:
    def index_workspace(path: str, max_files: int = 20000) -> ToolResult:
        root = resolve_allowed_path(path, settings.allowed_roots)
        if not root.is_dir():
            return ToolResult(False, None, f"No es una carpeta: {root}")
        return ToolResult(True, index.refresh(root, max_files=max_files))

    def search_workspace_index(
        query: str,
        root: str | None = None,
        limit: int = 100,
    ) -> ToolResult:
        clean = query.strip()
        if not clean:
            return ToolResult(False, None, "La búsqueda está vacía.")
        safe_root: Path | None = None
        if root:
            safe_root = resolve_allowed_path(root, settings.allowed_roots)
        return ToolResult(True, index.search(clean, safe_root, limit))

    return [
        Tool(
            name="index_workspace",
            description=(
                "Actualiza el índice local incremental de nombres y contenido de un proyecto. "
                "Úsalo antes de búsquedas repetidas en carpetas grandes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_files": {"type": "integer", "minimum": 100, "maximum": 100000},
                },
                "required": ["path"],
            },
            handler=index_workspace,
            category="code",
            risk=ToolRisk.READ,
        ),
        Tool(
            name="search_workspace_index",
            description="Busca rápidamente nombres y contenido en un índice local previamente creado.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "root": {"type": ["string", "null"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["query"],
            },
            handler=search_workspace_index,
            category="code",
        ),
    ]
