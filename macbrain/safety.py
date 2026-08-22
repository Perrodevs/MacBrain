from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable
from urllib.parse import urlparse


class SafetyError(ValueError):
    pass


def resolve_allowed_path(
    raw_path: str,
    allowed_roots: Iterable[Path],
    *,
    must_exist: bool = True,
) -> Path:
    if not raw_path or not raw_path.strip():
        raise SafetyError("La ruta está vacía.")

    candidate = Path(raw_path).expanduser().resolve()

    if must_exist and not candidate.exists():
        raise SafetyError(f"La ruta no existe: {candidate}")

    roots = tuple(root.resolve() for root in allowed_roots)
    if not any(candidate == root or candidate.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(root) for root in roots)
        raise SafetyError(
            f"Ruta fuera de las carpetas permitidas: {candidate}. "
            f"Permitidas: {allowed}"
        )

    return candidate


_APP_NAME = re.compile(r"^[\w .+\-()áéíóúÁÉÍÓÚñÑ]{1,100}$")


def validate_app_name(app_name: str) -> str:
    cleaned = app_name.strip()
    if not _APP_NAME.fullmatch(cleaned):
        raise SafetyError("Nombre de aplicación inválido.")
    return cleaned


def validate_volume(value: int | float | str) -> int:
    try:
        volume = int(value)
    except (TypeError, ValueError) as exc:
        raise SafetyError("El volumen debe ser un número entre 0 y 100.") from exc

    if volume < 0 or volume > 100:
        raise SafetyError("El volumen debe estar entre 0 y 100.")
    return volume


def validate_safe_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise SafetyError("Solo se permiten URLs http o https.")
    if not parsed.netloc:
        raise SafetyError("La URL no tiene dominio válido.")
    if parsed.username or parsed.password:
        raise SafetyError("No se permiten credenciales dentro de la URL.")
    return cleaned


def clamp_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return text[:limit] + f"\n\n… salida recortada ({omitted} caracteres omitidos)"
