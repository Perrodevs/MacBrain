from __future__ import annotations

from pathlib import Path

from macbrain.config import Settings


ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


EDITABLE_KEYS = {
    "MACBRAIN_PROVIDER",
    "MACBRAIN_ALLOWED_ROOTS",
    "MACBRAIN_MAX_HISTORY_MESSAGES",
    "MACBRAIN_MAX_CONTEXT_CHARS",
    "MACBRAIN_MAX_OUTPUT_CHARS",
    "MACBRAIN_PERMISSION_MODE",
    "MACBRAIN_CONFIRM_WRITES",
    "MACBRAIN_SPEAK_RESPONSES",
    "MACBRAIN_VOICE_NAME",
    "MACBRAIN_STATE_DIR",
    "MACBRAIN_MAX_CONTEXT_TOKENS",
    "MACBRAIN_CONTEXT_RESERVE_TOKENS",
    "MACBRAIN_AUTO_COMPACT",
    "MACBRAIN_TOOL_PROTOCOL",
    "MACBRAIN_COMMAND_TIMEOUT",
    "MACBRAIN_ISOLATE_VISION",
    "MACBRAIN_SPEECH_BACKEND",
    "MACBRAIN_WHISPER_MODEL",
    "MACBRAIN_ALLOW_ONLINE_SPEECH",
    "MACBRAIN_AGENT_PROFILE",
    "LM_STUDIO_MODEL",
    "LM_STUDIO_FAST_MODEL",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_BASE_URL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENROUTER_BASE_URL",
    "OLLAMA_API_KEY",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "MLX_MODEL",
    "MLX_FAST_MODEL",
    "MLX_BASE_URL",
}


def config_rows(settings: Settings) -> list[tuple[str, str]]:
    return [
        ("Proveedor", settings.provider),
        ("Endpoint", settings.base_url),
        ("Modelo", settings.model or "(primer modelo disponible)"),
        ("Raíces permitidas", ":".join(str(root) for root in settings.allowed_roots)),
        ("Modo permisos", settings.permission_mode),
        ("Confirmar escrituras", "sí" if settings.confirm_writes else "no"),
        ("Historial", str(settings.max_history_messages)),
        ("Contexto aprox.", str(settings.max_context_chars)),
        ("Contexto tokens", str(settings.max_context_tokens)),
        ("Reserva respuesta", str(settings.context_reserve_tokens)),
        ("Compactación", "automática" if settings.auto_compact else "manual"),
        ("Protocolo herramientas", settings.tool_protocol),
        ("Perfil", settings.agent_profile),
        ("Modelo rápido", settings.fast_model or "(modelo principal)"),
        ("Timeout comandos", f"{settings.command_timeout}s"),
        ("Voz", "activa" if settings.speak_responses else "inactiva"),
        ("Voz macOS", settings.voice_name or "(predeterminada)"),
        ("Entrada de voz", settings.speech_backend),
        ("Modelo Whisper", str(settings.whisper_model_path)),
        ("Voz online", "permitida" if settings.allow_online_speech else "bloqueada"),
        ("Visión aislada", "sí" if settings.isolate_vision else "no"),
        ("Memoria", str(settings.memory_path)),
        ("Estado y sesiones", str(settings.state_dir)),
    ]


def set_env_value(key: str, value: str, env_path: Path = ENV_PATH) -> None:
    clean_key = key.strip()
    if clean_key not in EDITABLE_KEYS:
        allowed = ", ".join(sorted(EDITABLE_KEYS))
        raise ValueError(f"Clave no editable. Permitidas: {allowed}")

    lines = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    replacement = f"{clean_key}={value.strip()}"
    updated = False
    next_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(f"{clean_key}="):
            next_lines.append(replacement)
            updated = True
        else:
            next_lines.append(line)

    if not updated:
        next_lines.append(replacement)

    env_path.write_text("\n".join(next_lines).rstrip() + "\n", encoding="utf-8")


def add_allowed_root(path: str, settings: Settings, env_path: Path = ENV_PATH) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"La carpeta no existe: {root}")

    roots = list(settings.allowed_roots)
    if root not in roots:
        roots.append(root)
    set_env_value("MACBRAIN_ALLOWED_ROOTS", ":".join(str(item) for item in roots), env_path)
    return root
