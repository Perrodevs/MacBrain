from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str | None
    allowed_roots: tuple[Path, ...]
    max_tool_steps: int
    max_output_chars: int
    request_timeout: float
    max_history_messages: int
    max_context_chars: int
    max_response_tokens: int | None
    memory_path: Path
    speak_responses: bool
    voice_name: str | None
    permission_mode: str
    confirm_writes: bool
    provider: str = "lmstudio"
    state_dir: Path = Path(".macbrain")
    max_context_tokens: int = 16000
    context_reserve_tokens: int = 2048
    auto_compact: bool = True
    tool_protocol: str = "auto"
    command_timeout: int = 120
    isolate_vision: bool = True
    speech_backend: str = "auto"
    allow_online_speech: bool = False
    whisper_model_path: Path = Path(".macbrain/models/ggml-base.bin")
    agent_profile: str = "auto"
    fast_model: str | None = None


def _parse_roots(raw: str) -> tuple[Path, ...]:
    roots: list[Path] = []
    for item in raw.split(":"):
        item = item.strip()
        if not item:
            continue
        path = Path(item).expanduser().resolve()
        roots.append(path)

    if not roots:
        raise ValueError("MACBRAIN_ALLOWED_ROOTS no contiene rutas válidas.")

    return tuple(roots)


def _parse_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} debe ser un número entero.") from exc
    return max(minimum, value)


def _parse_float(name: str, default: float, *, minimum: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} debe ser un número.") from exc
    return max(minimum, value)


def _parse_optional_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} debe ser un número entero.") from exc
    return max(1, value)


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "true" if default else "false").strip().lower()
    return raw in {"1", "true", "yes", "si", "sí", "on"}


def _parse_permission_mode() -> str:
    raw = os.getenv("MACBRAIN_PERMISSION_MODE", "safe").strip().lower()
    if raw not in {"safe", "advanced"}:
        return "safe"
    return raw


def _parse_choice(name: str, default: str, choices: set[str]) -> str:
    value = os.getenv(name, default).strip().lower()
    return value if value in choices else default


PROVIDER_DEFAULTS = {
    "lmstudio": {
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key": "lm-studio",
        "model_env": "LM_STUDIO_MODEL",
        "base_url_env": "LM_STUDIO_BASE_URL",
        "api_key_env": "LM_STUDIO_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": "",
        "model_env": "GEMINI_MODEL",
        "base_url_env": "GEMINI_BASE_URL",
        "api_key_env": "GEMINI_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key": "",
        "model_env": "OPENAI_MODEL",
        "base_url_env": "OPENAI_BASE_URL",
        "api_key_env": "OPENAI_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "",
        "model_env": "OPENROUTER_MODEL",
        "base_url_env": "OPENROUTER_BASE_URL",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key": "ollama",
        "model_env": "OLLAMA_MODEL",
        "base_url_env": "OLLAMA_BASE_URL",
        "api_key_env": "OLLAMA_API_KEY",
    },
    "mlx": {
        "base_url": "mlx://local",
        "api_key": "mlx-local",
        "model_env": "MLX_MODEL",
        "base_url_env": "MLX_BASE_URL",
        "api_key_env": "MLX_API_KEY",
    },
}


def _parse_provider() -> str:
    return _parse_choice(
        "MACBRAIN_PROVIDER",
        "lmstudio",
        set(PROVIDER_DEFAULTS),
    )


def _provider_value(provider: str, key: str) -> str:
    defaults = PROVIDER_DEFAULTS[provider]
    env_name = str(defaults[f"{key}_env"])
    return os.getenv(env_name, str(defaults[key])).strip()


def load_settings() -> Settings:
    load_dotenv()

    default_roots = "~/Developer:~/Projects:~/Documents:~/Desktop"
    default_memory_path = Path(__file__).resolve().parents[1] / ".macbrain_memory.json"
    default_state_dir = Path(__file__).resolve().parents[1] / ".macbrain"
    provider = _parse_provider()
    model_env = str(PROVIDER_DEFAULTS[provider]["model_env"])
    model = (os.getenv(model_env) or "").strip() or None

    return Settings(
        base_url=_provider_value(provider, "base_url").rstrip("/"),
        api_key=_provider_value(provider, "api_key"),
        model=model,
        allowed_roots=_parse_roots(
            os.getenv("MACBRAIN_ALLOWED_ROOTS", default_roots)
        ),
        max_tool_steps=_parse_int("MACBRAIN_MAX_TOOL_STEPS", 5, minimum=1),
        max_output_chars=_parse_int("MACBRAIN_MAX_OUTPUT_CHARS", 12000, minimum=1000),
        request_timeout=_parse_float("LM_STUDIO_TIMEOUT_SECONDS", 120.0, minimum=1.0),
        max_history_messages=_parse_int("MACBRAIN_MAX_HISTORY_MESSAGES", 20, minimum=0),
        max_context_chars=_parse_int("MACBRAIN_MAX_CONTEXT_CHARS", 60000, minimum=4000),
        max_response_tokens=_parse_optional_int("MACBRAIN_MAX_RESPONSE_TOKENS"),
        memory_path=Path(os.getenv("MACBRAIN_MEMORY_PATH", str(default_memory_path))).expanduser().resolve(),
        speak_responses=_parse_bool("MACBRAIN_SPEAK_RESPONSES", False),
        voice_name=(os.getenv("MACBRAIN_VOICE_NAME") or "").strip() or None,
        permission_mode=_parse_permission_mode(),
        confirm_writes=_parse_bool("MACBRAIN_CONFIRM_WRITES", True),
        provider=provider,
        state_dir=Path(
            os.getenv("MACBRAIN_STATE_DIR", str(default_state_dir))
        ).expanduser().resolve(),
        max_context_tokens=_parse_int(
            "MACBRAIN_MAX_CONTEXT_TOKENS", 16000, minimum=2048
        ),
        context_reserve_tokens=_parse_int(
            "MACBRAIN_CONTEXT_RESERVE_TOKENS", 2048, minimum=256
        ),
        auto_compact=_parse_bool("MACBRAIN_AUTO_COMPACT", True),
        tool_protocol=_parse_choice(
            "MACBRAIN_TOOL_PROTOCOL", "auto", {"auto", "native", "json"}
        ),
        command_timeout=_parse_int("MACBRAIN_COMMAND_TIMEOUT", 120, minimum=5),
        isolate_vision=_parse_bool("MACBRAIN_ISOLATE_VISION", True),
        speech_backend=_parse_choice(
            "MACBRAIN_SPEECH_BACKEND",
            "auto",
            {"auto", "whisper", "sphinx", "google"},
        ),
        allow_online_speech=_parse_bool("MACBRAIN_ALLOW_ONLINE_SPEECH", False),
        whisper_model_path=Path(
            os.getenv(
                "MACBRAIN_WHISPER_MODEL",
                str(default_state_dir / "models" / "ggml-base.bin"),
            )
        ).expanduser().resolve(),
        agent_profile=_parse_choice(
            "MACBRAIN_AGENT_PROFILE", "auto", {"auto", "assistant", "coding"}
        ),
        fast_model=(os.getenv("LM_STUDIO_FAST_MODEL") or "").strip() or None,
    )
