from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any

from macbrain.config import Settings
from macbrain.llm import LMStudioClient
from macbrain.registry import ToolRegistry


@dataclass(frozen=True)
class Diagnostic:
    name: str
    status: str
    detail: str


class EventLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **data: Any) -> None:
        safe_data = {
            key: value
            for key, value in data.items()
            if key not in {"content", "arguments", "messages", "api_key"}
        }
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            **safe_data,
        }
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            pass


def run_diagnostics(
    settings: Settings,
    llm: LMStudioClient,
    registry: ToolRegistry,
) -> list[Diagnostic]:
    checks: list[Diagnostic] = []
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    checks.append(Diagnostic("Estado local", "ok", str(settings.state_dir)))

    try:
        with sqlite3.connect(settings.state_dir / "state.db") as db:
            result = db.execute("PRAGMA integrity_check").fetchone()
        healthy = bool(result and result[0] == "ok")
        checks.append(Diagnostic("Base de sesiones", "ok" if healthy else "error", str(result[0] if result else "sin respuesta")))
    except sqlite3.Error as exc:
        checks.append(Diagnostic("Base de sesiones", "error", str(exc)))

    try:
        models = llm.list_models()
        checks.append(Diagnostic("LM Studio", "ok" if models else "warning", ", ".join(models) if models else "Servidor activo sin modelos"))
        details = llm.model_details()
        checks.append(
            Diagnostic(
                "Contexto del modelo",
                "ok",
                f"{details.get('id')} · {details.get('context_length')} tokens",
            )
        )
    except Exception as exc:
        checks.append(Diagnostic("LM Studio", "error", str(exc)))

    checks.append(Diagnostic("Herramientas", "ok", f"{len(registry.tools())} registradas"))
    checks.append(Diagnostic("Permisos", "ok", f"modo {settings.permission_mode}"))

    dependencies = {
        "OpenCV": "cv2",
        "Prompt Toolkit": "prompt_toolkit",
        "SpeechRecognition": "speech_recognition",
        "PyAudio": "pyaudio",
        "Whisper Python": "whisper",
    }
    for label, module in dependencies.items():
        available = importlib.util.find_spec(module) is not None
        optional = module in {"pyaudio", "whisper", "speech_recognition"}
        status = "ok" if available else ("optional" if optional else "warning")
        checks.append(Diagnostic(label, status, "disponible" if available else "no instalado"))

    model_exists = settings.whisper_model_path.is_file()
    checks.append(
        Diagnostic(
            "Modelo whisper.cpp",
            "ok" if model_exists else "optional",
            str(settings.whisper_model_path) if model_exists else "no instalado",
        )
    )

    commands = {
        "say": "Voz macOS",
        "open": "Apps/Finder",
        "osascript": "Automatización macOS",
        "whisper-cli": "Whisper.cpp",
    }
    for command, label in commands.items():
        path = shutil.which(command)
        checks.append(Diagnostic(label, "ok" if path else "warning", path or f"No se encontró {command}"))
    return checks
