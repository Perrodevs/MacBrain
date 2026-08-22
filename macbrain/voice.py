from __future__ import annotations

import platform
import re
import importlib.util
from pathlib import Path
import shutil
import tempfile

from macbrain.subprocess_utils import run_command


WAKE_WORD = "jarvis"


def speak_text(text: str, *, voice_name: str | None = None) -> str | None:
    if platform.system() != "Darwin":
        return "La respuesta por voz requiere macOS."

    clean_text = _speech_safe_text(text)
    if not clean_text:
        return None

    command = ["say"]
    if voice_name:
        command.extend(["-v", voice_name])
    command.append(clean_text[:1200])

    result = run_command(command, timeout=60, max_output_chars=2000)
    if result.returncode != 0:
        return result.stderr or "No se pudo reproducir voz."
    return None


def extract_wake_request(text: str, wake_word: str = WAKE_WORD) -> str | None:
    pattern = re.compile(rf"\b{re.escape(wake_word)}\b[:,]?\s*(.+)", re.IGNORECASE)
    match = pattern.search(text.strip())
    if not match:
        return None
    request = match.group(1).strip()
    return request or None


def listen_for_wake_request(
    *,
    wake_word: str = WAKE_WORD,
    timeout: int = 6,
    phrase_time_limit: int = 12,
    backend: str = "auto",
    allow_online: bool = False,
    whisper_model_path: Path | None = None,
) -> tuple[str | None, str | None]:
    try:
        import speech_recognition as sr
    except ImportError:
        return (
            None,
            "Para entrada por voz instala SpeechRecognition y PyAudio. En macOS, si PyAudio falla, instala primero PortAudio: brew install portaudio && pip install SpeechRecognition PyAudio",
        )

    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(
                source,
                timeout=max(1, timeout),
                phrase_time_limit=max(2, phrase_time_limit),
            )
    except Exception as exc:
        detail = str(exc)
        if "PyAudio" in detail or "pyaudio" in detail or "portaudio" in detail.lower():
            return (
                None,
                "No pude cargar PyAudio para el micrófono. En macOS ejecuta: brew install portaudio && pip install SpeechRecognition PyAudio",
            )
        return None, f"No pude acceder al micrófono: {exc}"

    transcript, transcription_error = _transcribe_audio(
        recognizer,
        audio,
        backend=backend,
        allow_online=allow_online,
        whisper_model_path=whisper_model_path,
    )
    if transcript is None:
        return None, transcription_error

    request = extract_wake_request(transcript, wake_word=wake_word)
    if request is None:
        return None, f"Escuché: {transcript}. Di '{wake_word}' seguido de tu petición."
    return request, None


def _transcribe_audio(
    recognizer: object,
    audio: object,
    *,
    backend: str,
    allow_online: bool,
    whisper_model_path: Path | None = None,
) -> tuple[str | None, str | None]:
    selected = backend.strip().lower()
    attempts: list[tuple[str, object]] = []
    errors: list[str] = []

    if selected in {"auto", "whisper"}:
        whisper_cli = shutil.which("whisper-cli")
        model_path = whisper_model_path.expanduser() if whisper_model_path else None
        if whisper_cli and model_path and model_path.is_file():
            attempts.append(
                (
                    "whisper.cpp local",
                    lambda: _recognize_whisper_cpp(audio, model_path, whisper_cli),
                )
            )
        elif selected == "whisper":
            if not whisper_cli:
                errors.append("whisper.cpp local: no se encontró whisper-cli")
            elif not model_path or not model_path.is_file():
                errors.append(f"whisper.cpp local: no se encontró el modelo {model_path}")

        if importlib.util.find_spec("whisper") is not None:
            attempts.append(
                (
                    "Whisper Python local",
                    lambda: recognizer.recognize_whisper(
                        audio, language="spanish", model="base"
                    ),
                )
            )
    if selected in {"auto", "sphinx"}:
        attempts.append(
            ("PocketSphinx local", lambda: recognizer.recognize_sphinx(audio, language="es-ES"))
        )
    if selected == "google" or (selected == "auto" and allow_online):
        if not allow_online:
            return None, "La transcripción online está desactivada en /config."
        attempts.append(
            ("Google Speech", lambda: recognizer.recognize_google(audio, language="es-MX"))
        )

    for label, attempt in attempts:
        try:
            transcript = str(attempt()).strip()
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            continue
        if transcript:
            return transcript, None

    if selected == "auto" and not allow_online:
        hint = (
            "No encontré un transcriptor local funcional. Instala whisper.cpp y "
            "configura MACBRAIN_WHISPER_MODEL, o activa explícitamente la voz online."
        )
    else:
        hint = f"No pude transcribir con el backend {selected}."
    detail = "; ".join(errors[-2:])
    return None, f"{hint} {detail}".strip()


def _recognize_whisper_cpp(audio: object, model_path: Path, executable: str) -> str:
    wav_data = audio.get_wav_data(convert_rate=16000, convert_width=2)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            handle.write(wav_data)
            temp_path = Path(handle.name)
        result = run_command(
            [
                executable,
                "-m",
                str(model_path),
                "-f",
                str(temp_path),
                "-l",
                "es",
                "-nt",
                "-np",
            ],
            timeout=90,
            max_output_chars=12000,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr or "whisper-cli terminó con error")
        transcript = result.stdout.strip()
        if not transcript:
            raise RuntimeError("whisper-cli no devolvió texto")
        return transcript
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _speech_safe_text(text: str) -> str:
    cleaned = re.sub(r"```.*?```", " código omitido ", text, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()
