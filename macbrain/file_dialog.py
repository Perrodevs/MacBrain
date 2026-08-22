from __future__ import annotations

from pathlib import Path
import platform
import subprocess


FOLDER_PICKER_ALIASES = {
    "",
    "ruta",
    "carpeta",
    "folder",
    "elegir",
    "seleccionar",
    "buscar",
    "explorar",
    "finder",
    "abrir finder",
    "elige ruta",
    "selecciona ruta",
    "seleccionar ruta",
    "choose",
    "pick",
}


def wants_folder_picker(value: str) -> bool:
    return " ".join(value.strip().lower().split()) in FOLDER_PICKER_ALIASES


def choose_folder(prompt: str = "Elige una carpeta para MacBrain") -> Path | None:
    if platform.system() != "Darwin":
        raise RuntimeError("El selector de carpetas sólo está disponible en macOS.")

    script = (
        'POSIX path of (choose folder with prompt '
        f'{_applescript_string(prompt)})'
    )
    result = subprocess.run(
        ["osascript", "-e", script],
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.lower()
        if "user canceled" in stderr or "cancelado" in stderr:
            return None
        raise RuntimeError(result.stderr.strip() or "No se pudo abrir el selector de carpetas.")

    selected = result.stdout.strip()
    if not selected:
        return None
    return Path(selected).expanduser().resolve()


def _applescript_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
