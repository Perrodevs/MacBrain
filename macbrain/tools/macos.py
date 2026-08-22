from __future__ import annotations

import platform
from pathlib import Path

from macbrain.config import Settings
from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk
from macbrain.safety import resolve_allowed_path, validate_app_name, validate_safe_url
from macbrain.subprocess_utils import run_command


def _applescript_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def make_macos_tools(settings: Settings) -> list[Tool]:
    def open_application(app_name: str) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_name = validate_app_name(app_name)
        result = run_command(
            ["open", "-a", safe_name],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo abrir la app.")

        return ToolResult(True, {"opened": safe_name})

    def close_application(app_name: str, confirm: bool = False) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_name = validate_app_name(app_name)
        if not confirm:
            return ToolResult(
                False,
                {
                    "needs_confirmation": True,
                    "app_name": safe_name,
                },
                f"Confirma explícitamente si quieres cerrar {safe_name}.",
            )

        script = f"tell application {_applescript_string(safe_name)} to quit"
        result = run_command(
            ["osascript", "-e", script],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or f"No se pudo cerrar {safe_name}.")

        return ToolResult(True, {"closed": safe_name})

    def list_applications(limit: int = 100) -> ToolResult:
        safe_limit = max(1, min(int(limit), 300))
        apps: list[str] = []

        for folder in ("/Applications", str(Path.home() / "Applications")):
            path = Path(folder)
            if not path.exists():
                continue
            for item in sorted(path.glob("*.app")):
                apps.append(item.stem)
                if len(apps) >= safe_limit:
                    break

        return ToolResult(True, {"applications": apps, "count": len(apps)})

    def open_safe_url(url: str) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_url = validate_safe_url(url)
        result = run_command(
            ["open", safe_url],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo abrir la URL.")
        return ToolResult(True, {"opened_url": safe_url})

    def show_notification(title: str, message: str) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_title = title.strip()[:80]
        safe_message = message.strip()[:240]
        if not safe_title or not safe_message:
            return ToolResult(False, None, "La notificación necesita título y mensaje.")

        result = run_command(
            [
                "osascript",
                "-e",
                "display notification "
                f"{_applescript_string(safe_message)} with title {_applescript_string(safe_title)}",
            ],
            timeout=8,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo mostrar la notificación.")
        return ToolResult(True, {"title": safe_title, "message": safe_message})

    def open_folder_in_finder(path: str) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        if not safe_path.is_dir():
            return ToolResult(False, None, f"No es una carpeta: {safe_path}")

        result = run_command(
            ["open", str(safe_path)],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo abrir la carpeta.")
        return ToolResult(True, {"opened_folder": str(safe_path)})

    def reveal_in_finder(path: str) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_path = resolve_allowed_path(path, settings.allowed_roots)
        result = run_command(
            ["open", "-R", str(safe_path)],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo mostrar en Finder.")
        return ToolResult(True, {"revealed_path": str(safe_path)})

    def run_apple_shortcut(shortcut_name: str, input_text: str | None = None) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        name = shortcut_name.strip()
        if not name:
            return ToolResult(False, None, "El nombre del atajo no puede estar vacío.")

        cmd = ["shortcuts", "run", name]
        if input_text is not None:
            cmd.extend(["-i", input_text])

        result = run_command(
            cmd,
            timeout=30,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or f"Fallo al ejecutar atajo '{name}'.")
        return ToolResult(True, {"shortcut": name, "output": result.stdout.strip() or "Atajo ejecutado con éxito."})

    def list_apple_shortcuts() -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        result = run_command(
            ["shortcuts", "list"],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudieron listar los atajos.")

        shortcuts = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return ToolResult(True, {"shortcuts": shortcuts, "count": len(shortcuts)})

    def create_macos_reminder(
        title: str,
        list_name: str | None = None,
        notes: str | None = None,
        due_date: str | None = None,
    ) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_title = _applescript_string(title.strip())
        props = [f"name:{safe_title}"]
        if notes:
            props.append(f"body:{_applescript_string(notes.strip())}")
        if due_date:
            props.append(f"due date:date {_applescript_string(due_date.strip())}")
        props_str = "{" + ", ".join(props) + "}"

        if list_name:
            target_list_script = f'list {_applescript_string(list_name.strip())}'
        else:
            target_list_script = "default list"

        script = f"""
        tell application "Reminders"
            set targetList to {target_list_script}
            make new reminder at end of targetList with properties {props_str}
        end tell
        """
        result = run_command(
            ["osascript", "-e", script],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo crear el recordatorio.")
        return ToolResult(True, {"created": title, "list": list_name or "default"})

    def list_macos_reminders(list_name: str | None = None, limit: int = 20) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_limit = max(1, min(int(limit), 100))
        if list_name:
            target_list_script = f'list {_applescript_string(list_name.strip())}'
        else:
            target_list_script = "default list"

        script = f"""
        tell application "Reminders"
            set targetList to {target_list_script}
            set remList to (reminders of targetList whose completed is false)
            set output to ""
            set maxCount to {safe_limit}
            set currentCount to 0
            repeat with rem in remList
                if currentCount >= maxCount then exit repeat
                set remName to name of rem
                set output to output & remName & "\\n"
                set currentCount to currentCount + 1
            end repeat
            return output
        end tell
        """
        result = run_command(
            ["osascript", "-e", script],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudieron listar los recordatorios.")

        items = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return ToolResult(True, {"reminders": items, "count": len(items)})

    def create_calendar_event(
        title: str,
        start_date: str,
        end_date: str | None = None,
        calendar_name: str | None = None,
        notes: str | None = None,
    ) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        safe_title = _applescript_string(title.strip())
        safe_start = _applescript_string(start_date.strip())
        props = [f"summary:{safe_title}", f"start date:date {safe_start}"]
        if end_date:
            props.append(f"end date:date {_applescript_string(end_date.strip())}")
        if notes:
            props.append(f"description:{_applescript_string(notes.strip())}")
        props_str = "{" + ", ".join(props) + "}"

        if calendar_name:
            target_cal = f'calendar {_applescript_string(calendar_name.strip())}'
        else:
            target_cal = "first calendar"

        script = f"""
        tell application "Calendar"
            tell {target_cal}
                make new event with properties {props_str}
            end tell
        end tell
        """
        result = run_command(
            ["osascript", "-e", script],
            timeout=10,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo crear el evento en el calendario.")
        return ToolResult(True, {"event": title, "start_date": start_date, "calendar": calendar_name or "default"})

    return [
        Tool(
            name="open_application",
            description="Abre una aplicación instalada en macOS por su nombre.",
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Nombre, por ejemplo: Spotify o Visual Studio Code.",
                    }
                },
                "required": ["app_name"],
            },
            handler=open_application,
            examples=["Abre Spotify", "Abre Visual Studio Code"],
            category="macos",
            risk=ToolRisk.SENSITIVE,
        ),
        Tool(
            name="close_application",
            description="Cierra una aplicación de macOS solo con confirmación explícita.",
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Nombre, por ejemplo: Spotify o Visual Studio Code.",
                    },
                    "confirm": {
                        "type": "boolean",
                        "description": "Debe ser true solo cuando el usuario confirmó cerrar la app.",
                    },
                },
                "required": ["app_name"],
            },
            handler=close_application,
            category="macos",
            risk=ToolRisk.SENSITIVE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
        Tool(
            name="list_applications",
            description="Lista aplicaciones .app disponibles en las carpetas de aplicaciones.",
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 300}
                },
            },
            handler=list_applications,
            examples=["Qué aplicaciones tengo instaladas"],
        ),
        Tool(
            name="open_safe_url",
            description="Abre una página web segura con esquema http o https.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=open_safe_url,
        ),
        Tool(
            name="show_notification",
            description="Muestra una notificación de macOS con título y mensaje validados.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "message": {"type": "string"},
                },
                "required": ["title", "message"],
            },
            handler=show_notification,
        ),
        Tool(
            name="open_folder_in_finder",
            description="Abre una carpeta permitida en Finder.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=open_folder_in_finder,
        ),
        Tool(
            name="reveal_in_finder",
            description="Muestra un archivo, carpeta o app permitida en Finder.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=reveal_in_finder,
        ),
        Tool(
            name="run_apple_shortcut",
            description="Ejecuta un Atajo de Siri/macOS (Shortcuts) por su nombre.",
            parameters={
                "type": "object",
                "properties": {
                    "shortcut_name": {"type": "string", "description": "Nombre exacto del atajo."},
                    "input_text": {"type": "string", "description": "Texto o argumento de entrada opcional."},
                },
                "required": ["shortcut_name"],
            },
            handler=run_apple_shortcut,
            category="macos",
            risk=ToolRisk.SENSITIVE,
        ),
        Tool(
            name="list_apple_shortcuts",
            description="Lista los Atajos de Siri/macOS disponibles en el sistema.",
            parameters={"type": "object", "properties": {}},
            handler=list_apple_shortcuts,
            category="macos",
        ),
        Tool(
            name="create_macos_reminder",
            description="Crea un nuevo recordatorio en la app Recordatorios (Reminders) de macOS.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Texto del recordatorio."},
                    "list_name": {"type": "string", "description": "Nombre de la lista (opcional)."},
                    "notes": {"type": "string", "description": "Notas adicionales (opcional)."},
                    "due_date": {"type": "string", "description": "Fecha y hora límite en formato fecha de macOS (opcional)."},
                },
                "required": ["title"],
            },
            handler=create_macos_reminder,
            category="macos",
            risk=ToolRisk.WRITE,
        ),
        Tool(
            name="list_macos_reminders",
            description="Lista los recordatorios pendientes de la app Recordatorios de macOS.",
            parameters={
                "type": "object",
                "properties": {
                    "list_name": {"type": "string", "description": "Nombre de la lista (opcional)."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            handler=list_macos_reminders,
            category="macos",
        ),
        Tool(
            name="create_calendar_event",
            description="Crea un evento en el Calendario de macOS.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Título del evento."},
                    "start_date": {"type": "string", "description": "Fecha y hora de inicio (ej. '25/12/2026 10:00:00')."},
                    "end_date": {"type": "string", "description": "Fecha y hora de fin (opcional)."},
                    "calendar_name": {"type": "string", "description": "Nombre del calendario (opcional)."},
                    "notes": {"type": "string", "description": "Descripción o notas del evento (opcional)."},
                },
                "required": ["title", "start_date"],
            },
            handler=create_calendar_event,
            category="macos",
            risk=ToolRisk.WRITE,
        ),
    ]
