from __future__ import annotations

from pathlib import Path
import fnmatch
import os
import shutil

from macbrain.cancellation import check_cancelled
from macbrain.config import Settings
from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk
from macbrain.safety import resolve_allowed_path
from macbrain.workspace import CheckpointStore


IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".idea",
    ".vscode",
    "Library",
    ".Trash",
    "dist",
    "build",
}


def _format_bytes(value: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{value} B"


def _path_kind(path: Path) -> str:
    if path.is_symlink():
        return "symlink"
    if path.suffix == ".app" and path.is_dir():
        return "application"
    if path.is_dir():
        return "directory"
    if path.is_file():
        return "file"
    return "other"


def _entry_info(path: Path, base: Path | None = None) -> dict[str, object]:
    kind = _path_kind(path)
    try:
        stat = path.lstat() if kind == "symlink" else path.stat()
    except OSError:
        stat = None

    info: dict[str, object] = {
        "path": str(path),
        "name": path.name,
        "kind": kind,
        "relative_path": str(path.relative_to(base)) if base else path.name,
        "size_bytes": stat.st_size if stat and kind == "file" else None,
    }
    if kind == "symlink":
        info["size_note"] = "Enlace simbólico; no se sigue el destino automáticamente."
    if kind == "directory":
        info["size_note"] = "No se calcula tamaño recursivo de carpetas."
    return info


def _directory_size(path: Path, *, max_depth: int, max_files: int) -> tuple[int, int, bool]:
    total = 0
    files_seen = 0
    truncated = False
    for current, dirs, files in os.walk(path):
        check_cancelled()
        current_path = Path(current)
        depth = len(current_path.relative_to(path).parts)
        dirs[:] = [
            d for d in dirs
            if d not in IGNORED_DIRS and depth < max_depth
        ]
        if depth >= max_depth:
            truncated = True

        for filename in files:
            check_cancelled()
            file_path = current_path / filename
            if file_path.is_symlink():
                continue
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
            files_seen += 1
            if files_seen >= max_files:
                return total, files_seen, True
    return total, files_seen, truncated


def _trash_directory(settings: Settings) -> Path:
    configured = os.getenv("MACBRAIN_TRASH_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.home() / ".Trash").resolve()


def _unique_trash_path(trash: Path, name: str) -> Path:
    candidate = trash / name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    for index in range(1, 1000):
        numbered = trash / f"{stem} {index}{suffix}"
        if not numbered.exists():
            return numbered
    raise OSError("No se pudo generar un nombre único en la Papelera.")


def make_file_tools(
    settings: Settings,
    checkpoints: CheckpointStore | None = None,
) -> list[Tool]:
    def allowed_roots() -> ToolResult:
        return ToolResult(
            True,
            {"roots": [str(root) for root in settings.allowed_roots]},
        )

    def search_files(
        query: str,
        root: str | None = None,
        limit: int = 50,
        max_depth: int = 6,
    ) -> ToolResult:
        safe_limit = max(1, min(int(limit), 200))
        safe_depth = max(1, min(int(max_depth), 12))
        query = query.strip()
        if not query:
            return ToolResult(False, None, "La búsqueda está vacía.")

        roots = (
            [resolve_allowed_path(root, settings.allowed_roots)]
            if root
            else [r for r in settings.allowed_roots if r.exists()]
        )

        matches: list[dict[str, object]] = []
        lowered = query.lower()
        has_glob = any(char in query for char in "*?[]")

        for base in roots:
            for current, dirs, files in os.walk(base):
                check_cancelled()
                current_path = Path(current)
                relative_depth = len(current_path.relative_to(base).parts)
                dirs[:] = [
                    d for d in dirs
                    if d not in IGNORED_DIRS and relative_depth < safe_depth
                ]

                for filename in files:
                    check_cancelled()
                    is_match = (
                        fnmatch.fnmatch(filename.lower(), lowered)
                        if has_glob
                        else lowered in filename.lower()
                    )
                    if not is_match:
                        continue

                    path = current_path / filename
                    try:
                        size = None if path.is_symlink() else path.stat().st_size
                    except OSError:
                        size = None

                    matches.append(
                        {
                            "path": str(path),
                            "name": filename,
                            "size_bytes": size,
                        }
                    )
                    if len(matches) >= safe_limit:
                        return ToolResult(
                            True,
                            {"matches": matches, "truncated": True},
                        )

        return ToolResult(
            True,
            {"matches": matches, "truncated": False},
        )

    def list_directory(
        path: str,
        recursive: bool = False,
        max_depth: int = 3,
        limit: int = 200,
    ) -> ToolResult:
        root = resolve_allowed_path(path, settings.allowed_roots)
        if not root.is_dir():
            return ToolResult(False, None, f"No es una carpeta: {root}")

        safe_depth = max(1, min(int(max_depth), 8))
        safe_limit = max(1, min(int(limit), 500))
        entries: list[dict[str, object]] = []

        if recursive:
            for current, dirs, files in os.walk(root):
                check_cancelled()
                current_path = Path(current)
                depth = len(current_path.relative_to(root).parts)
                dirs[:] = [
                    d for d in dirs
                    if d not in IGNORED_DIRS and depth < safe_depth
                ]
                for name in sorted([*dirs, *files]):
                    check_cancelled()
                    path_item = current_path / name
                    entries.append(_entry_info(path_item, root))
                    if len(entries) >= safe_limit:
                        return ToolResult(
                            True,
                            {
                                "root": str(root),
                                "entries": entries,
                                "count": len(entries),
                                "recursive": True,
                                "truncated": True,
                            },
                        )
        else:
            for item in sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if item.name in IGNORED_DIRS:
                    continue
                entries.append(_entry_info(item, root))
                if len(entries) >= safe_limit:
                    return ToolResult(
                        True,
                        {
                            "root": str(root),
                            "entries": entries,
                            "count": len(entries),
                            "recursive": False,
                            "truncated": True,
                        },
                    )

        return ToolResult(
            True,
            {
                "root": str(root),
                "entries": entries,
                "count": len(entries),
                "recursive": bool(recursive),
                "truncated": False,
            },
        )

    def get_path_info(path: str) -> ToolResult:
        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        info = _entry_info(safe_path)
        if safe_path.is_dir():
            try:
                visible_children = [
                    child for child in safe_path.iterdir()
                    if child.name not in IGNORED_DIRS
                ]
            except OSError:
                visible_children = []
            info["child_count"] = len(visible_children)
        return ToolResult(True, info)

    def analyze_directory(
        path: str,
        max_depth: int = 5,
        limit: int = 300,
    ) -> ToolResult:
        root = resolve_allowed_path(path, settings.allowed_roots)
        if not root.is_dir():
            return ToolResult(False, None, f"No es una carpeta: {root}")

        safe_depth = max(1, min(int(max_depth), 10))
        safe_limit = max(1, min(int(limit), 1000))
        project_markers = {
            "README.md",
            "requirements.txt",
            "pyproject.toml",
            "package.json",
            "Cargo.toml",
            "go.mod",
            "pom.xml",
            "build.gradle",
            "Makefile",
            "Dockerfile",
            ".env.example",
        }
        markers: list[dict[str, object]] = []
        counts = {"files": 0, "directories": 0, "applications": 0, "symlinks": 0, "other": 0}

        for current, dirs, files in os.walk(root):
            check_cancelled()
            current_path = Path(current)
            depth = len(current_path.relative_to(root).parts)
            dirs[:] = [
                d for d in dirs
                if d not in IGNORED_DIRS and depth < safe_depth
            ]

            for directory in dirs:
                kind = _path_kind(current_path / directory)
                counts["applications" if kind == "application" else "directories"] += 1

            for filename in files:
                check_cancelled()
                file_path = current_path / filename
                kind = _path_kind(file_path)
                if kind == "symlink":
                    counts["symlinks"] += 1
                elif kind == "file":
                    counts["files"] += 1
                else:
                    counts["other"] += 1

                if filename in project_markers or filename.lower().endswith((".py", ".md", ".toml", ".json")):
                    markers.append(_entry_info(file_path, root))
                    if len(markers) >= safe_limit:
                        return ToolResult(
                            True,
                            {
                                "root": str(root),
                                "counts": counts,
                                "notable_files": markers,
                                "truncated": True,
                                "note": "Las subcarpetas fueron analizadas hasta la profundidad configurada.",
                            },
                        )

        return ToolResult(
            True,
            {
                "root": str(root),
                "counts": counts,
                "notable_files": markers,
                "truncated": False,
                "note": "Las subcarpetas fueron analizadas hasta la profundidad configurada.",
            },
        )

    def create_text_file(
        path: str,
        content: str,
        overwrite: bool = False,
    ) -> ToolResult:
        safe_path = resolve_allowed_path(path, settings.allowed_roots, must_exist=False)
        parent = resolve_allowed_path(str(safe_path.parent), settings.allowed_roots)
        if not parent.is_dir():
            return ToolResult(False, None, f"La carpeta destino no existe: {parent}")
        if safe_path.exists() and not overwrite:
            return ToolResult(
                False,
                {"path": str(safe_path), "exists": True, "needs_overwrite_confirmation": True},
                "El archivo ya existe. Confirma explícitamente si quieres sobrescribirlo.",
            )
        if safe_path.exists() and not safe_path.is_file():
            return ToolResult(False, None, f"La ruta existe pero no es un archivo: {safe_path}")

        text = str(content)
        max_chars = 20000
        if len(text) > max_chars:
            return ToolResult(False, None, f"El contenido supera el límite de {max_chars} caracteres.")

        try:
            checkpoint = checkpoints.save(safe_path, "create_text_file") if checkpoints else None
            safe_path.write_text(text, encoding="utf-8")
        except OSError as exc:
            return ToolResult(False, None, f"No se pudo escribir el archivo: {exc}")

        return ToolResult(
            True,
            {
                "path": str(safe_path),
                "name": safe_path.name,
                "bytes_written": safe_path.stat().st_size,
                "overwritten": bool(overwrite),
                "checkpoint_id": checkpoint.id if checkpoint else None,
            },
        )

    def move_to_trash(path: str) -> ToolResult:
        raw_path_obj = Path(path).expanduser()
        if raw_path_obj.is_symlink():
            return ToolResult(False, None, "Por seguridad no muevo enlaces simbólicos a la Papelera.")
        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        if not safe_path.exists():
            return ToolResult(False, None, f"No existe: {safe_path}")
        if safe_path.is_symlink():
            return ToolResult(False, None, "Por seguridad no muevo enlaces simbólicos a la Papelera.")
        if safe_path == safe_path.anchor:
            return ToolResult(False, None, "No se puede mover una raíz del sistema a la Papelera.")
        if safe_path.name in {"", ".", ".."}:
            return ToolResult(False, None, "La ruta no parece ser un archivo o carpeta válido.")

        trash = _trash_directory(settings)
        try:
            trash.mkdir(parents=True, exist_ok=True)
            destination = _unique_trash_path(trash, safe_path.name)
            shutil.move(str(safe_path), str(destination))
        except OSError as exc:
            return ToolResult(False, None, f"No se pudo mover a la Papelera: {exc}")

        return ToolResult(
            True,
            {
                "path": str(safe_path),
                "trashed_path": str(destination),
                "name": safe_path.name,
                "kind": _path_kind(destination),
                "recoverable": True,
            },
        )

    def find_large_items(
        root: str | None = None,
        limit: int = 15,
        max_depth: int = 4,
        max_files_per_directory: int = 5000,
    ) -> ToolResult:
        roots = (
            [resolve_allowed_path(root, settings.allowed_roots)]
            if root
            else [r for r in settings.allowed_roots if r.exists()]
        )
        safe_limit = max(1, min(int(limit), 50))
        safe_depth = max(1, min(int(max_depth), 8))
        safe_max_files = max(100, min(int(max_files_per_directory), 50000))

        items: list[dict[str, object]] = []
        errors: list[dict[str, str]] = []

        for base in roots:
            check_cancelled()
            if not base.exists():
                continue
            try:
                children = [
                    child for child in base.iterdir()
                    if child.name not in IGNORED_DIRS and not child.is_symlink()
                ]
            except OSError as exc:
                errors.append({"path": str(base), "error": str(exc)})
                continue

            for child in children:
                check_cancelled()
                kind = _path_kind(child)
                try:
                    if child.is_file():
                        size = child.stat().st_size
                        files_seen = 1
                        truncated = False
                    elif child.is_dir():
                        size, files_seen, truncated = _directory_size(
                            child,
                            max_depth=safe_depth,
                            max_files=safe_max_files,
                        )
                    else:
                        continue
                except OSError as exc:
                    errors.append({"path": str(child), "error": str(exc)})
                    continue

                items.append(
                    {
                        "path": str(child),
                        "name": child.name,
                        "kind": kind,
                        "size_bytes": size,
                        "size_human": _format_bytes(size),
                        "files_counted": files_seen,
                        "truncated": truncated,
                    }
                )

        items.sort(key=lambda item: int(item["size_bytes"]), reverse=True)
        return ToolResult(
            True,
            {
                "roots": [str(path) for path in roots],
                "items": items[:safe_limit],
                "count": min(len(items), safe_limit),
                "scanned_count": len(items),
                "max_depth": safe_depth,
                "errors": errors,
                "note": "Los tamaños de carpetas son calculados recursivamente con límites de seguridad.",
            },
        )

    return [
        Tool(
            name="get_allowed_roots",
            description="Muestra las carpetas dentro de las cuales MacBrain puede operar.",
            parameters={"type": "object", "properties": {}},
            handler=allowed_roots,
        ),
        Tool(
            name="search_files",
            description="Busca archivos por parte del nombre o patrón glob dentro de rutas permitidas.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Texto o patrón, por ejemplo .py, *.md o README.",
                    },
                    "root": {
                        "type": ["string", "null"],
                        "description": "Ruta permitida. Si se omite, busca en todas.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 12},
                },
                "required": ["query"],
            },
            handler=search_files,
            examples=["Busca archivos Python", "Encuentra README.md"],
        ),
        Tool(
            name="list_directory",
            description="Lista el contenido de una carpeta permitida, opcionalmente incluyendo subcarpetas.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "recursive": {"type": "boolean"},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 8},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["path"],
            },
            handler=list_directory,
            examples=["Lista mi escritorio", "Lista esta carpeta incluyendo subcarpetas"],
        ),
        Tool(
            name="get_path_info",
            description="Obtiene información precisa de un archivo, carpeta, enlace o app permitida.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=get_path_info,
        ),
        Tool(
            name="analyze_directory",
            description="Analiza una carpeta permitida y sus subcarpetas para detectar archivos relevantes y tipos de contenido.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 10},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
                "required": ["path"],
            },
            handler=analyze_directory,
            examples=["Analiza esta carpeta del escritorio", "Revisa las subcarpetas de este proyecto"],
        ),
        Tool(
            name="create_text_file",
            description=(
                "Crea un archivo de texto dentro de una ruta permitida. "
                "No sobrescribe archivos existentes salvo que overwrite=true."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Ruta completa permitida, por ejemplo ~/Desktop/hello.py.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Contenido textual UTF-8 a escribir.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Solo true si el usuario confirmó sobrescribir.",
                    },
                },
                "required": ["path", "content"],
            },
            handler=create_text_file,
            examples=["Crea ~/Desktop/hello.py con print('hello')"],
            category="files",
            risk=ToolRisk.WRITE,
            confirmation=ConfirmationMode.WHEN_CONFIGURED,
        ),
        Tool(
            name="move_to_trash",
            description=(
                "Mueve un archivo o carpeta permitida a la Papelera de macOS. "
                "Úsala cuando el usuario diga borrar, eliminar, quitar o mandar a la papelera. "
                "Es recuperable desde la Papelera y no usa rm."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Ruta completa permitida del archivo o carpeta a mover a la Papelera.",
                    },
                },
                "required": ["path"],
            },
            handler=move_to_trash,
            examples=["Borra ~/Desktop/nota.txt", "Manda a la papelera este archivo"],
            category="files",
            risk=ToolRisk.WRITE,
            confirmation=ConfirmationMode.WHEN_CONFIGURED,
        ),
        Tool(
            name="find_large_items",
            description=(
                "Encuentra los archivos o carpetas que más pesan dentro de rutas permitidas. "
                "Calcula tamaños de carpetas recursivamente con límites de seguridad."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "root": {
                        "type": ["string", "null"],
                        "description": "Ruta permitida a escanear. Si se omite, usa todas las raíces existentes.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 8},
                    "max_files_per_directory": {"type": "integer", "minimum": 100, "maximum": 50000},
                },
            },
            handler=find_large_items,
            examples=["Qué es lo que más pesa", "Qué ocupa más espacio en mi escritorio"],
        ),
    ]
