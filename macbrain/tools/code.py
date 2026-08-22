from __future__ import annotations

from pathlib import Path
import difflib
import os
import re
import sys
from typing import Any

from macbrain.cancellation import check_cancelled
from macbrain.config import Settings
from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk
from macbrain.safety import clamp_text, resolve_allowed_path
from macbrain.subprocess_utils import run_command
from macbrain.workspace import CheckpointStore


IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".idea",
    ".vscode",
    "dist",
    "build",
    ".macbrain",
}

TEXT_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".json", ".toml",
    ".yaml", ".yml", ".md", ".txt", ".html", ".css", ".scss", ".rs",
    ".go", ".java", ".kt", ".swift", ".c", ".h", ".cpp", ".hpp",
    ".sh", ".zsh", ".fish", ".sql", ".xml", ".ini", ".cfg",
}

ALLOWED_EXECUTABLES = {
    "python", "python3", "pytest", "ruff", "black", "mypy",
    "npm", "npx", "pnpm", "yarn", "cargo", "go", "swift", "make",
}

BLOCKED_ARGUMENTS = {"-c", "--eval", "-e"}


def make_code_tools(settings: Settings, checkpoints: CheckpointStore) -> list[Tool]:
    def read_text_file(
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        max_chars: int = 20000,
    ) -> ToolResult:
        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        if not safe_path.is_file():
            return ToolResult(False, None, f"No es un archivo: {safe_path}")
        if safe_path.stat().st_size > 5_000_000:
            return ToolResult(False, None, "El archivo supera el límite de lectura de 5 MB.")
        try:
            text = safe_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolResult(False, None, "El archivo no parece ser texto UTF-8.")
        lines = text.splitlines()
        first = max(1, int(start_line))
        last = len(lines) if end_line is None else max(first, int(end_line))
        selected = lines[first - 1:last]
        numbered = "\n".join(
            f"{number:>6}  {line}"
            for number, line in enumerate(selected, start=first)
        )
        safe_max = max(1000, min(int(max_chars), settings.max_output_chars))
        return ToolResult(
            True,
            {
                "path": str(safe_path),
                "start_line": first,
                "end_line": min(last, len(lines)),
                "total_lines": len(lines),
                "content": clamp_text(numbered, safe_max),
                "truncated": len(numbered) > safe_max,
            },
        )

    def search_text(
        query: str,
        root: str | None = None,
        file_glob: str | None = None,
        regex: bool = False,
        case_sensitive: bool = False,
        limit: int = 100,
    ) -> ToolResult:
        clean_query = query.strip()
        if not clean_query:
            return ToolResult(False, None, "La búsqueda está vacía.")
        roots = (
            [resolve_allowed_path(root, settings.allowed_roots)]
            if root
            else [item for item in settings.allowed_roots if item.exists()]
        )
        safe_limit = max(1, min(int(limit), 500))
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(clean_query if regex else re.escape(clean_query), flags)
        except re.error as exc:
            return ToolResult(False, None, f"Expresión regular inválida: {exc}")

        matches: list[dict[str, Any]] = []
        files_scanned = 0
        for base in roots:
            if base.is_file():
                candidates = [base]
            else:
                candidates = []
                for current, dirs, files in os.walk(base):
                    check_cancelled()
                    dirs[:] = [name for name in dirs if name not in IGNORED_DIRS]
                    candidates.extend(Path(current) / name for name in files)
            for file_path in candidates:
                check_cancelled()
                if file_glob and not file_path.match(file_glob):
                    continue
                if not file_glob and file_path.suffix.lower() not in TEXT_SUFFIXES and file_path.name not in {"Makefile", "Dockerfile"}:
                    continue
                try:
                    if file_path.stat().st_size > 1_000_000:
                        continue
                    lines = file_path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue
                files_scanned += 1
                for line_number, line in enumerate(lines, start=1):
                    if not pattern.search(line):
                        continue
                    matches.append(
                        {
                            "path": str(file_path),
                            "line": line_number,
                            "text": line[:500],
                        }
                    )
                    if len(matches) >= safe_limit:
                        return ToolResult(True, {
                            "query": clean_query,
                            "matches": matches,
                            "files_scanned": files_scanned,
                            "truncated": True,
                        })
        return ToolResult(True, {
            "query": clean_query,
            "matches": matches,
            "files_scanned": files_scanned,
            "truncated": False,
        })

    def apply_text_edits(path: str, edits: list[dict[str, str]]) -> ToolResult:
        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        if not safe_path.is_file():
            return ToolResult(False, None, f"No es un archivo: {safe_path}")
        if not edits:
            return ToolResult(False, None, "No se recibieron ediciones.")
        try:
            original = safe_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolResult(False, None, "El archivo no parece ser texto UTF-8.")

        updated = original
        replacements = 0
        for index, edit in enumerate(edits, start=1):
            if not isinstance(edit, dict):
                return ToolResult(False, None, f"La edición {index} no es un objeto.")
            old_text = str(edit.get("old_text", ""))
            new_text = str(edit.get("new_text", ""))
            if not old_text:
                return ToolResult(False, None, f"La edición {index} no contiene old_text.")
            count = updated.count(old_text)
            if count == 0:
                return ToolResult(False, None, f"La edición {index} no coincide con el archivo actual.")
            if count > 1:
                return ToolResult(
                    False,
                    {"edit": index, "occurrences": count},
                    f"La edición {index} coincide {count} veces; usa un fragmento más específico.",
                )
            updated = updated.replace(old_text, new_text, 1)
            replacements += 1

        checkpoint = checkpoints.save(safe_path, "apply_text_edits")
        _atomic_write_text(safe_path, updated)
        return ToolResult(True, {
            "path": str(safe_path),
            "edits_applied": replacements,
            "checkpoint_id": checkpoint.id,
            "before_chars": len(original),
            "after_chars": len(updated),
        })

    def preview_text_edits(path: str, edits: list[dict[str, str]]) -> ToolResult:
        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        if not safe_path.is_file():
            return ToolResult(False, None, f"No es un archivo: {safe_path}")
        try:
            original = safe_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolResult(False, None, "El archivo no parece ser texto UTF-8.")
        updated = original
        for index, edit in enumerate(edits, start=1):
            if not isinstance(edit, dict):
                return ToolResult(False, None, f"La edición {index} no es un objeto.")
            old_text = str(edit.get("old_text", ""))
            new_text = str(edit.get("new_text", ""))
            count = updated.count(old_text) if old_text else 0
            if count != 1:
                return ToolResult(
                    False,
                    {"edit": index, "occurrences": count},
                    f"La edición {index} debe coincidir exactamente una vez; coincide {count}.",
                )
            updated = updated.replace(old_text, new_text, 1)
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=str(safe_path),
                tofile=str(safe_path),
            )
        )
        return ToolResult(True, {
            "path": str(safe_path),
            "edits": len(edits),
            "diff": clamp_text(diff, settings.max_output_chars),
            "truncated": len(diff) > settings.max_output_chars,
        })

    def inspect_project(path: str) -> ToolResult:
        root = resolve_allowed_path(path, settings.allowed_roots)
        if not root.is_dir():
            return ToolResult(False, None, f"No es una carpeta: {root}")
        markers = {
            "pyproject.toml": "python", "requirements.txt": "python",
            "package.json": "javascript", "Cargo.toml": "rust",
            "go.mod": "go", "Package.swift": "swift", "pom.xml": "java",
            "build.gradle": "java", "Dockerfile": "container",
        }
        found: list[dict[str, str]] = []
        languages: set[str] = set()
        file_count = 0
        for current, dirs, files in os.walk(root):
            check_cancelled()
            relative = Path(current).relative_to(root)
            if len(relative.parts) >= 6:
                dirs[:] = []
            else:
                dirs[:] = [name for name in dirs if name not in IGNORED_DIRS]
            for name in files:
                file_count += 1
                if name in markers:
                    languages.add(markers[name])
                    found.append({"path": str(Path(current) / name), "type": markers[name]})
        return ToolResult(True, {
            "root": str(root),
            "project_types": sorted(languages),
            "markers": found,
            "files_seen": file_count,
            "suggested_test_command": _suggest_test_command(root, languages),
        })

    def run_workspace_command(
        command: list[str],
        cwd: str,
        timeout_seconds: int | None = None,
    ) -> ToolResult:
        safe_cwd = resolve_allowed_path(cwd, settings.allowed_roots)
        if not safe_cwd.is_dir():
            return ToolResult(False, None, f"No es una carpeta: {safe_cwd}")
        validated, error = _validate_command(command, safe_cwd, settings.allowed_roots)
        if error:
            return ToolResult(False, None, error)
        timeout = settings.command_timeout if timeout_seconds is None else max(5, min(int(timeout_seconds), 600))
        result = run_command(
            validated,
            cwd=str(safe_cwd),
            timeout=timeout,
            max_output_chars=settings.max_output_chars,
        )
        return ToolResult(result.returncode == 0, {
            "command": validated,
            "cwd": str(safe_cwd),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }, None if result.returncode == 0 else f"El comando terminó con código {result.returncode}.")

    def undo_last_file_change() -> ToolResult:
        output = checkpoints.restore_last(settings.allowed_roots)
        return ToolResult(bool(output.get("restored")), output, None if output.get("restored") else str(output.get("reason")))

    return [
        Tool(
            name="read_text_file",
            description="Lee líneas concretas de un archivo de texto permitido con números de línea.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": ["integer", "null"], "minimum": 1},
                    "max_chars": {"type": "integer", "minimum": 1000, "maximum": 50000},
                },
                "required": ["path"],
            },
            handler=read_text_file,
            category="code",
        ),
        Tool(
            name="search_text",
            description="Busca texto o una expresión regular dentro del contenido de archivos permitidos.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "root": {"type": ["string", "null"]},
                    "file_glob": {"type": ["string", "null"]},
                    "regex": {"type": "boolean"},
                    "case_sensitive": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["query"],
            },
            handler=search_text,
            category="code",
        ),
        Tool(
            name="preview_text_edits",
            description="Genera un diff unificado sin modificar el archivo para validar ediciones propuestas.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
            handler=preview_text_edits,
            category="code",
        ),
        Tool(
            name="apply_text_edits",
            description=(
                "Edita un archivo aplicando reemplazos exactos old_text/new_text. "
                "Cada old_text debe aparecer una sola vez; crea un punto de restauración."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
            handler=apply_text_edits,
            category="code",
            risk=ToolRisk.WRITE,
            confirmation=ConfirmationMode.WHEN_CONFIGURED,
        ),
        Tool(
            name="inspect_project",
            description="Inspecciona recursivamente un proyecto y detecta lenguajes, marcadores y pruebas probables.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=inspect_project,
            category="code",
        ),
        Tool(
            name="run_workspace_command",
            description=(
                "Ejecuta sin shell un comando de desarrollo aprobado dentro de una carpeta permitida. "
                "Úsalo para pruebas, compilación y formato; el runtime siempre pedirá permiso."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "array", "items": {"type": "string"}},
                    "cwd": {"type": "string"},
                    "timeout_seconds": {"type": ["integer", "null"], "minimum": 5, "maximum": 600},
                },
                "required": ["command", "cwd"],
            },
            handler=run_workspace_command,
            category="code",
            risk=ToolRisk.EXECUTE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
        Tool(
            name="undo_last_file_change",
            description="Restaura el último archivo modificado por MacBrain en la sesión actual.",
            parameters={"type": "object", "properties": {}},
            handler=undo_last_file_change,
            category="code",
            risk=ToolRisk.WRITE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
    ]


def _atomic_write_text(path: Path, content: str) -> None:
    mode = path.stat().st_mode
    temporary = path.with_name(f".{path.name}.macbrain.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.chmod(mode)
    temporary.replace(path)


def _suggest_test_command(root: Path, languages: set[str]) -> list[str] | None:
    if "python" in languages:
        if (root / "pytest.ini").exists() or (root / "pyproject.toml").exists():
            return [sys.executable, "-m", "pytest"]
        return [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    if "javascript" in languages:
        return ["npm", "test"]
    if "rust" in languages:
        return ["cargo", "test"]
    if "go" in languages:
        return ["go", "test", "./..."]
    if "swift" in languages:
        return ["swift", "test"]
    return None


def is_risky_build_command(command: list[str]) -> tuple[bool, str]:
    """Identifies dynamic, opaque or risky build/execution subcommands that must require interactive confirmation."""
    if not isinstance(command, list) or not command:
        return True, "Comando vacío o formato inválido."

    args = [str(item).strip() for item in command if str(item).strip()]
    if not args:
        return True, "Comando vacío."

    exe = Path(args[0]).name.lower()
    subargs = args[1:]

    # 1. npx is always dynamic package downloading/execution
    if exe == "npx":
        return True, "Uso de 'npx' para descarga o ejecución dinámica de paquetes."

    # 2. make can execute arbitrary shell recipes in Makefiles
    if exe == "make":
        if any(flag in subargs for flag in ("-f", "--file", "-C", "--directory")):
            return True, "Uso de 'make' con archivo o directorio personalizado."
        if any("=" in arg for arg in subargs):
            return True, "Uso de 'make' con sobreescritura de variables."
        # Standard safe targets: 'test', 'check'
        targets = [arg for arg in subargs if not arg.startswith("-")]
        if not targets or any(t not in {"test", "check"} for t in targets):
            target_str = ", ".join(targets) if targets else "por defecto"
            return True, f"Ejecución de Makefile con target opaco o potencialmente destructivo ({target_str})."
        return False, ""

    # 3. npm / pnpm / yarn
    if exe in {"npm", "pnpm", "yarn"}:
        if any(flag in subargs for flag in ("-e", "--eval", "-c", "--command", "exec")):
            return True, f"Uso de '{exe}' con ejecución directa o evaluación dinámica."
        # Check subcommands
        subcommands = [arg for arg in subargs if not arg.startswith("-")]
        if not subcommands:
            return True, f"Ejecución de '{exe}' sin subcomando explícito."
        primary = subcommands[0]
        if primary in {"install", "add", "publish", "run", "exec", "start", "serve"}:
            if primary == "run" and len(subcommands) > 1:
                script_name = subcommands[1]
                if script_name not in {"test", "lint", "check", "typecheck", "build"}:
                    return True, f"Ejecución de script npm no estándar ('{script_name}')."
            elif primary != "test":
                return True, f"Ejecución del subcomando '{primary}' en '{exe}'."
        elif primary not in {"test", "lint", "check", "typecheck", "build"}:
            return True, f"Subcomando no estándar '{primary}' en '{exe}'."
        return False, ""

    # 4. cargo (Rust)
    if exe == "cargo":
        subcommands = [arg for arg in subargs if not arg.startswith("-")]
        if not subcommands:
            return True, "Ejecución de 'cargo' sin subcomando explícito."
        primary = subcommands[0]
        if primary in {"run", "install", "clean", "publish", "yank"}:
            return True, f"Ejecución de subcomando potencialmente dinámico ('cargo {primary}')."
        if primary not in {"test", "check", "clippy", "fmt", "build"}:
            return True, f"Subcomando de cargo no reconocido ('cargo {primary}')."
        return False, ""

    # 5. swift
    if exe == "swift":
        subcommands = [arg for arg in subargs if not arg.startswith("-")]
        if any(flag in subargs for flag in ("-e", "-i", "repl", "run")):
            return True, "Uso de 'swift' con ejecución dinámica o interactiva."
        if not subcommands or subcommands[0] not in {"test", "build"}:
            return True, "Ejecución de 'swift' con subcomando no verificado."
        return False, ""

    # 6. python / python3
    if exe.startswith("python") or Path(args[0]).resolve() == Path(sys.executable).resolve():
        if any(flag in subargs for flag in BLOCKED_ARGUMENTS):
            return True, "Intento de ejecución de código Python inline."
        if "-m" in subargs:
            m_index = subargs.index("-m")
            if m_index + 1 < len(subargs):
                module = subargs[m_index + 1]
                if module not in {"unittest", "pytest", "ruff", "black", "mypy"}:
                    return True, f"Ejecución del módulo Python dinámico '{module}'."
        else:
            scripts = [arg for arg in subargs if not arg.startswith("-") and arg.endswith(".py")]
            if scripts:
                return True, f"Ejecución de script Python ('{scripts[0]}')."
        return False, ""

    return False, ""


def _validate_command(
    command: list[str],
    cwd: Path,
    allowed_roots: tuple[Path, ...],
) -> tuple[list[str], str | None]:
    if not isinstance(command, list) or not command or len(command) > 100:
        return [], "El comando debe ser una lista no vacía de argumentos."
    values = [str(item) for item in command]
    if any(not value or "\x00" in value or len(value) > 2000 for value in values):
        return [], "El comando contiene un argumento inválido."

    executable = Path(values[0]).expanduser()
    executable_name = executable.name
    if executable_name not in ALLOWED_EXECUTABLES and executable.resolve() != Path(sys.executable).resolve():
        return [], f"Ejecutable no permitido: {values[0]}."
    if executable_name.startswith("python") or executable.resolve() == Path(sys.executable).resolve():
        if any(argument in BLOCKED_ARGUMENTS for argument in values[1:]):
            return [], "No se permite ejecutar código Python inline; usa un archivo dentro del workspace."
        for argument in values[1:]:
            if argument.startswith("-"):
                continue
            candidate = cwd / argument
            if candidate.suffix == ".py" and candidate.exists():
                try:
                    resolve_allowed_path(str(candidate), allowed_roots)
                except Exception as exc:
                    return [], str(exc)
    return values, None
