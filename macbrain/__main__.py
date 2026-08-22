from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
import select
import sys
import termios
import time
import tty

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from macbrain.agent import Agent
from macbrain.cancellation import CancellationToken, OperationCancelled
from macbrain.config import PROVIDER_DEFAULTS, Settings, load_settings
from macbrain.diagnostics import EventLogger, run_diagnostics
from macbrain.file_dialog import choose_folder, wants_folder_picker
from macbrain.llm import LMStudioClient
from macbrain.memory import MemoryStore
from macbrain.registry import build_registry
from macbrain.safety import resolve_allowed_path
from macbrain.sessions import SessionContext, SessionRecord, SessionStore
from macbrain.ui import RunDisplay, TerminalUI
from macbrain.user_config import add_allowed_root, config_rows, set_env_value
from macbrain.voice import extract_wake_request, listen_for_wake_request, speak_text
from macbrain.workspace import CheckpointStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHANGELOG_PATH = PROJECT_ROOT / "CHANGELOG.md"
VERSION = "0.3"


CONFIG_FIELDS = [
    ("MACBRAIN_PROVIDER", "Proveedor lmstudio/gemini/openai/openrouter/ollama"),
    ("LM_STUDIO_MODEL", "Modelo LM Studio"),
    ("GEMINI_MODEL", "Modelo Gemini"),
    ("OPENAI_MODEL", "Modelo OpenAI"),
    ("OPENROUTER_MODEL", "Modelo OpenRouter"),
    ("OLLAMA_MODEL", "Modelo Ollama"),
    ("GEMINI_API_KEY", "API key Gemini"),
    ("OPENAI_API_KEY", "API key OpenAI"),
    ("OPENROUTER_API_KEY", "API key OpenRouter"),
    ("MACBRAIN_ALLOWED_ROOTS", "Raíces permitidas"),
    ("MACBRAIN_PERMISSION_MODE", "Modo safe/advanced"),
    ("MACBRAIN_CONFIRM_WRITES", "Confirmar escrituras true/false"),
    ("MACBRAIN_MAX_HISTORY_MESSAGES", "Mensajes de historial"),
    ("MACBRAIN_MAX_CONTEXT_TOKENS", "Contexto en tokens"),
    ("MACBRAIN_CONTEXT_RESERVE_TOKENS", "Reserva para respuesta"),
    ("MACBRAIN_AUTO_COMPACT", "Compactación automática true/false"),
    ("MACBRAIN_TOOL_PROTOCOL", "Protocolo auto/native/json"),
    ("MACBRAIN_AGENT_PROFILE", "Perfil auto/assistant/coding"),
    ("LM_STUDIO_FAST_MODEL", "Modelo rápido para resúmenes"),
    ("MACBRAIN_MAX_OUTPUT_CHARS", "Salida máxima de herramientas"),
    ("MACBRAIN_COMMAND_TIMEOUT", "Timeout de comandos"),
    ("MACBRAIN_SPEAK_RESPONSES", "Voz activa true/false"),
    ("MACBRAIN_VOICE_NAME", "Voz macOS"),
    ("MACBRAIN_SPEECH_BACKEND", "Entrada auto/whisper/sphinx/google"),
    ("MACBRAIN_WHISPER_MODEL", "Modelo local de whisper.cpp"),
    ("MACBRAIN_ALLOW_ONLINE_SPEECH", "Permitir voz online true/false"),
    ("MACBRAIN_ISOLATE_VISION", "Aislar cámara true/false"),
]


class MacBrainApp:
    def __init__(self) -> None:
        self.console = Console()
        self.settings = load_settings()
        self.session_store = SessionStore(self.settings.state_dir / "state.db")
        self.session = self.session_store.latest() or self.session_store.create(
            self._initial_cwd()
        )
        self.session_context = SessionContext(self.session_store, self.session.id)
        self.checkpoints = CheckpointStore(self.settings.state_dir / "state.db")
        self.checkpoints.set_session(self.session.id)
        self.logger = EventLogger(self.settings.state_dir / "events.jsonl")
        self.speak_enabled = self.settings.speak_responses
        self._build_runtime()
        self.ui = TerminalUI(
            self.console,
            self.settings.state_dir / "prompt_history",
            self._status_bar,
        )

    def _initial_cwd(self) -> Path:
        cwd = Path.cwd().resolve()
        try:
            return resolve_allowed_path(str(cwd), self.settings.allowed_roots)
        except Exception:
            for root in self.settings.allowed_roots:
                if root.exists() and root.is_dir():
                    return root
        return PROJECT_ROOT

    def _build_runtime(self) -> None:
        self.llm = LMStudioClient(self.settings)
        self.memory = MemoryStore(self.settings.memory_path)
        self.registry = build_registry(
            self.settings,
            memory=self.memory,
            checkpoints=self.checkpoints,
            session_context=self.session_context,
        )
        self.agent = Agent(
            llm=self.llm,
            registry=self.registry,
            max_steps=self.settings.max_tool_steps,
            max_history_messages=self.settings.max_history_messages,
            max_context_chars=self.settings.max_context_chars,
            max_context_tokens=self.settings.max_context_tokens,
            context_reserve_tokens=self.settings.context_reserve_tokens,
            auto_compact=self.settings.auto_compact,
            memory=self.memory,
            session_store=self.session_store,
            session_id=self.session.id,
            event_sink=lambda event, payload: self.logger.emit(
                event, session_id=self.session_context.session_id, **payload
            ),
            profile=self.settings.agent_profile,
        )

    def reload_runtime(self) -> None:
        previous_state_dir = self.settings.state_dir
        self.settings = load_settings()
        if self.settings.state_dir != previous_state_dir:
            self.session_store = SessionStore(self.settings.state_dir / "state.db")
            self.session = self.session_store.latest() or self.session_store.create(
                self._initial_cwd()
            )
            self.session_context = SessionContext(self.session_store, self.session.id)
            self.checkpoints = CheckpointStore(self.settings.state_dir / "state.db")
            self.logger = EventLogger(self.settings.state_dir / "events.jsonl")
        self.session_context.switch(self.session.id)
        self.checkpoints.set_session(self.session.id)
        self.speak_enabled = self.settings.speak_responses
        self._build_runtime()

    def switch_session(self, record: SessionRecord) -> None:
        self.session = record
        self.session_context.switch(record.id)
        self.checkpoints.set_session(record.id)
        self.agent.switch_session(record.id)

    def _status_bar(self) -> str:
        status = self.agent.context_status()
        model = self.settings.model or "modelo automático"
        cwd = Path(self.session.cwd).name or self.session.cwd
        return (
            f" {model}  |  {status['estimated_tokens']}/{status['max_context_tokens']} tok  "
            f"|  {self.settings.agent_profile}/{self.settings.permission_mode}  "
            f"|  {cwd}  |  sesión {self.session.id} "
        )

    def agent_name(self) -> str:
        facts = self.memory.load()
        return (
            facts.get("macbrain_agent.name")
            or facts.get("agent.name")
            or facts.get("agent_name")
            or "MacBrain"
        )

    def run(self) -> None:
        self.console.clear()
        self._welcome()
        while True:
            try:
                user_text = self.ui.ask()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\nHasta luego.")
                break
            if not user_text:
                continue
            try:
                command_result = self._handle_command(user_text)
            except Exception as exc:
                self.console.print(Panel(str(exc), title="Error", border_style="red"))
                continue
            if command_result == "exit":
                self.console.print("Hasta luego.")
                break
            if command_result == "handled":
                continue

            wake_request = extract_wake_request(user_text)
            if wake_request:
                user_text = wake_request
            self._answer_user(user_text)

    def _welcome(self) -> None:
        self.console.print(
            Panel.fit(
                f"[bold cyan]{self.agent_name()} {VERSION}[/bold cyan]\n"
                "Agente local para macOS · sesiones, memoria y herramientas seguras\n\n"
                f"Sesión [bold]{self.session.id}[/bold] · {self.session.title}\n"
                f"Proveedor [bold]{self.settings.provider}[/bold] · "
                f"Modelo [bold]{self.settings.model or 'automático'}[/bold]\n"
                "Opciones: lmstudio, gemini, openai, openrouter, ollama\n"
                "Escribe [bold]/ayuda[/bold] para ver comandos.",
                border_style="cyan",
            )
        )

    def _answer_user(self, user_text: str) -> None:
        self.logger.emit("run_started", session_id=self.session.id)
        started = time.monotonic()
        try:
            answer = _run_agent_with_escape(
                console=self.console,
                agent=self.agent,
                user_text=user_text,
            )
        except Exception as exc:
            self.logger.emit(
                "run_failed",
                session_id=self.session.id,
                error_type=type(exc).__name__,
            )
            self.console.print(Panel(str(exc), title="Error", border_style="red"))
            return
        if answer is None:
            self.logger.emit("run_cancelled", session_id=self.session.id)
            return
        self.session = self.session_store.get(self.session.id)
        self.logger.emit(
            "run_completed",
            session_id=self.session.id,
            duration_ms=round((time.monotonic() - started) * 1000),
        )
        self.ui.answer(answer, self.agent_name())
        if self.speak_enabled:
            error = speak_text(answer, voice_name=self.settings.voice_name)
            if error:
                self.ui.notice(error, "red")

    def _handle_command(self, raw: str) -> str | None:
        command = " ".join(raw.strip().split())
        lowered = command.lower()
        if lowered in {"/salir", "/exit", "salir"}:
            return "exit"
        if not lowered.startswith("/"):
            return None

        if lowered in {"/ayuda", "/help"}:
            self.console.print(_help_panel())
        elif lowered in {"/limpiar", "/clear"}:
            self.console.clear()
            self._welcome()
        elif lowered in {"/changelog", "/changelogs", "/cambios"}:
            content = CHANGELOG_PATH.read_text(encoding="utf-8") if CHANGELOG_PATH.exists() else "Sin cambios registrados."
            self.console.print(Panel(Markdown(content), title="Changelog", border_style="magenta"))
        elif lowered in {"/estado", "/status"}:
            self._print_status()
        elif lowered in {"/doctor", "/diagnostico"}:
            self._print_doctor()
        elif lowered in {"/modelos", "/models"}:
            self._print_models()
        elif lowered in {"/modelo", "/model"}:
            self._print_current_model()
        elif lowered.startswith("/modelo ") or lowered.startswith("/model "):
            self._handle_model_command(command)
        elif lowered in {"/proveedor", "/provider"}:
            self._print_providers()
        elif lowered.startswith("/proveedor ") or lowered.startswith("/provider "):
            self._handle_provider_command(command)
        elif lowered in {"/contexto", "/tokens"}:
            self._print_context()
        elif lowered in {"/compactar", "/compact"}:
            with self.console.status("[cyan]Compactando contexto...[/cyan]"):
                summary = self.agent.compact()
            self.ui.notice("Contexto compactado." if summary else "Todavía no hay suficiente historial para compactar.", "green")
        elif lowered in {"/config view", "/config ver"}:
            self.console.print(_config_panel(self.settings))
        elif lowered == "/config":
            if _config_editor(self.console, self.settings):
                self.reload_runtime()
                self.ui.notice("Configuración aplicada en esta sesión.", "green")
        elif lowered.startswith("/config set "):
            assignment = command[len("/config set "):].strip()
            if "=" not in assignment:
                raise ValueError("Usa /config set CLAVE=valor")
            key, value = assignment.split("=", 1)
            set_env_value(key, value)
            self.reload_runtime()
            if key.strip() == "MACBRAIN_PERMISSION_MODE":
                self._apply_permission_mode_overrides(value.strip().lower())
            else:
                self.ui.notice("Configuración guardada y aplicada.", "green")
        elif lowered.startswith("/config add-root "):
            root = add_allowed_root(command[len("/config add-root "):], self.settings)
            self.reload_runtime()
            self.ui.notice(f"Raíz permitida agregada: {root}", "green")
        elif lowered.startswith("/config modo permisos"):
            value = lowered.removeprefix("/config modo permisos").strip()
            if value in {"advanced", "avanzado", "total"}:
                set_env_value("MACBRAIN_PERMISSION_MODE", "advanced")
                self.reload_runtime()
                self._apply_permission_mode_overrides("advanced")
            elif value in {"safe", "seguro", "normal"}:
                set_env_value("MACBRAIN_PERMISSION_MODE", "safe")
                self.reload_runtime()
                self._apply_permission_mode_overrides("safe")
            self._print_permissions()
        elif lowered in {"/permisos", "/permissions"}:
            self._print_permissions()
        elif lowered.startswith("/permisos "):
            self._set_permission(command)
        elif lowered in {"/herramientas", "/tools"}:
            self._print_tools()
        elif lowered.startswith("/perfil ") or lowered.startswith("/profile "):
            profile = lowered.split(maxsplit=1)[1]
            if profile not in {"auto", "assistant", "coding"}:
                raise ValueError("Usa /perfil auto|assistant|coding")
            set_env_value("MACBRAIN_AGENT_PROFILE", profile)
            self.reload_runtime()
            self.ui.notice(f"Perfil activo: {profile}", "green")
        elif lowered in {"/skills", "/habilidades"}:
            result = self.registry.execute("list_skills", {})
            table = Table("Skill", "Descripción", box=None)
            for item in (result.output or {}).get("skills", []):
                table.add_row(item["name"], item["description"])
            if not (result.output or {}).get("skills"):
                table.add_row("-", f"Agrega skills en {self.settings.state_dir / 'skills'}")
            self.console.print(Panel(table, title="Skills", border_style="cyan"))
        elif lowered in {"/memoria", "/memory"}:
            self._print_memory()
        elif lowered in {"/plan"}:
            self._print_plan()
        elif lowered in {"/sesiones", "/sessions"}:
            self._print_sessions()
        elif lowered.startswith("/sesiones ") or lowered.startswith("/sessions "):
            session_id = command.split(maxsplit=1)[1]
            self.switch_session(self._resolve_session(session_id))
            self.ui.notice(f"Sesión reanudada: {self.session.id} · {self.session.title}", "green")
        elif lowered.startswith("/titulo ") or lowered.startswith("/title "):
            title = command.split(maxsplit=1)[1]
            self._rename_current_session(title)
        elif lowered.startswith("/renombrar ") or lowered.startswith("/rename "):
            title = command.split(maxsplit=1)[1]
            self._rename_current_session(title)
        elif lowered in {"/nuevo", "/new"}:
            self.switch_session(self.session_store.create(Path(self.session.cwd)))
            self.ui.notice(f"Nueva sesión: {self.session.id}", "green")
        elif lowered.startswith("/reanudar ") or lowered.startswith("/resume "):
            session_id = command.split(maxsplit=1)[1]
            self.switch_session(self._resolve_session(session_id))
            self.ui.notice(f"Sesión reanudada: {self.session.id} · {self.session.title}", "green")
        elif lowered == "/cd" or lowered.startswith("/cd "):
            path = self._resolve_cd_path(command)
            if not path.is_dir():
                raise ValueError(f"No es una carpeta: {path}")
            self.session_store.set_cwd(self.session.id, path)
            self.session = self.session_store.get(self.session.id)
            self.ui.notice(f"Carpeta de trabajo: {path}", "green")
        elif lowered in {"/deshacer", "/undo"}:
            answer = self.agent.request_tool(
                "undo_last_file_change", request_text="/deshacer"
            )
            self.ui.answer(answer, self.agent_name())
        elif lowered in {"/voz", "/voz on", "/voice on"}:
            set_env_value("MACBRAIN_SPEAK_RESPONSES", "true")
            self.reload_runtime()
            self.ui.notice("Voz activada.", "green")
        elif lowered in {"/voz off", "/voice off"}:
            set_env_value("MACBRAIN_SPEAK_RESPONSES", "false")
            self.reload_runtime()
            self.ui.notice("Voz desactivada.", "yellow")
        elif lowered in {"/escuchar", "/jarvis"}:
            self._listen_once()
        elif lowered in {"/escuchar continuo", "/jarvis continuo"}:
            self._listen_continuously()
        else:
            self.ui.notice(f"Comando desconocido: {command}. Usa /ayuda.", "yellow")
        return "handled"

    def _listen_once(self) -> None:
        self.ui.notice("Escuchando: di Jarvis seguido de tu petición.", "cyan")
        request, error = listen_for_wake_request(
            backend=self.settings.speech_backend,
            allow_online=self.settings.allow_online_speech,
            whisper_model_path=self.settings.whisper_model_path,
        )
        if error:
            self.ui.notice(error, "red")
        elif request:
            self.ui.notice(f"Escuché: {request}", "cyan")
            self._answer_user(request)

    def _listen_continuously(self) -> None:
        self.ui.notice("Modo continuo activo. Presiona Ctrl+C para volver al teclado.", "cyan")
        try:
            while True:
                self._listen_once()
        except KeyboardInterrupt:
            self.ui.notice("Modo continuo detenido.", "yellow")

    def _print_status(self) -> None:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan")
        table.add_column()
        table.add_row("Agente", self.agent_name())
        table.add_row("Sesión", f"{self.session.id} · {self.session.title}")
        table.add_row("Carpeta", self.session.cwd)
        table.add_row("Proveedor", self.settings.provider)
        table.add_row("Modelo", self.settings.model or "Selección automática")
        table.add_row("Endpoint", self.settings.base_url)
        table.add_row("Permisos", self.settings.permission_mode)
        table.add_row("Protocolo", self.settings.tool_protocol)
        table.add_row("Perfil", self.settings.agent_profile)
        table.add_row("Voz", "activa" if self.speak_enabled else "inactiva")
        table.add_row("Pendiente", self.agent.pending_action.tool if self.agent.pending_action else "ninguna")
        self.console.print(Panel(table, title="Estado", border_style="cyan"))

    def _print_context(self) -> None:
        status = self.agent.context_status()
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan")
        table.add_column()
        table.add_row("Uso estimado", f"{status['estimated_tokens']} tokens")
        table.add_row("Ventana efectiva", f"{status['max_context_tokens']} tokens")
        table.add_row("Límite configurado", f"{status['configured_context_tokens']} tokens")
        if status["detected_context_tokens"]:
            table.add_row("Ventana de LM Studio", f"{status['detected_context_tokens']} tokens")
        table.add_row("Esquemas de herramientas", f"{status['tool_schema_tokens']} tokens")
        table.add_row("Reserva", f"{status['context_reserve_tokens']} tokens")
        table.add_row("Historial activo", f"{status['history_messages']} mensajes")
        table.add_row("Resumen", "sí" if status["has_summary"] else "no")
        table.add_row("Memoria", f"{status['memory_facts']} recuerdos")
        self.console.print(Panel(table, title="Contexto", border_style="magenta"))

    def _print_doctor(self) -> None:
        table = Table("Estado", "Componente", "Detalle", box=None)
        colors = {"ok": "green", "warning": "yellow", "error": "red", "optional": "dim"}
        for check in run_diagnostics(self.settings, self.llm, self.registry):
            table.add_row(f"[{colors.get(check.status, 'white')}]{check.status}[/{colors.get(check.status, 'white')}]", check.name, check.detail)
        self.console.print(Panel(table, title="Diagnóstico", border_style="cyan"))

    def _print_models(self) -> None:
        try:
            models = self.llm.model_catalog()
        except RuntimeError as exc:
            raise RuntimeError(
                f"No pude listar modelos para {self.settings.provider}: {exc}"
            ) from exc
        active = self.settings.model or "(automático)"
        table = Table("Modelo", "Nombre", "Contexto", "Activo", box=None)
        for model in models:
            model_id = str(model.get("id", ""))
            context = model.get("context_length")
            table.add_row(
                model_id,
                str(model.get("name") or ""),
                str(context) if context else "",
                "sí" if model_id == self.settings.model else "",
            )
        if not models:
            table.add_row("-", "No hay modelos disponibles", "", "")
        self.console.print(
            Panel(
                table,
                title=f"Modelos · {self.settings.provider}",
                subtitle=f"actual: {active} · /modelo use NOMBRE · /modelo auto",
                border_style="cyan",
            )
        )

    def _print_current_model(self) -> None:
        self.ui.notice(
            f"Proveedor: {self.settings.provider} · Modelo: {self.settings.model or 'automático'}",
            "cyan",
        )

    def _handle_model_command(self, command: str) -> None:
        parts = command.split(maxsplit=2)
        if len(parts) < 2:
            self._print_current_model()
            return
        action = parts[1].lower()
        if action in {"auto", "automatico", "automático", "default"}:
            self._set_current_model("")
            return
        if action not in {"use", "usar", "set"} or len(parts) != 3:
            raise ValueError("Usa /modelo use NOMBRE o /modelo auto")
        model = parts[2].strip()
        self._set_current_model(model)

    def _set_current_model(self, model: str) -> None:
        if model:
            try:
                available = self.llm.list_models()
            except RuntimeError:
                available = []
            if available and model not in available:
                choices = "\n".join(f"- {item}" for item in available)
                raise ValueError(f"Modelo no encontrado: {model}\nDisponibles:\n{choices}")
        env_key = str(PROVIDER_DEFAULTS[self.settings.provider]["model_env"])
        set_env_value(env_key, model)
        if self.settings.provider == "lmstudio":
            set_env_value("LM_STUDIO_MODEL", model)
        self.reload_runtime()
        self.ui.notice(
            f"Modelo activo: {self.settings.model or 'automático'}",
            "green",
        )

    def _print_providers(self) -> None:
        table = Table("Proveedor", "Endpoint", "Activo", box=None)
        for provider, values in PROVIDER_DEFAULTS.items():
            table.add_row(
                provider,
                str(values["base_url"]),
                "sí" if provider == self.settings.provider else "",
            )
        self.console.print(
            Panel(
                table,
                title="Proveedores",
                subtitle="/proveedor use lmstudio|gemini|openai|openrouter|ollama",
                border_style="cyan",
            )
        )

    def _handle_provider_command(self, command: str) -> None:
        parts = command.split(maxsplit=2)
        if len(parts) == 2 and parts[1].lower() in PROVIDER_DEFAULTS:
            provider = parts[1].lower()
        elif len(parts) == 3 and parts[1].lower() in {"use", "usar", "set"}:
            provider = parts[2].lower()
        else:
            raise ValueError("Usa /proveedor use lmstudio|gemini|openai|openrouter|ollama")
        if provider not in PROVIDER_DEFAULTS:
            raise ValueError("Proveedor no válido.")
        set_env_value("MACBRAIN_PROVIDER", provider)
        self.reload_runtime()
        self.ui.notice(
            f"Proveedor activo: {self.settings.provider} · Modelo: {self.settings.model or 'automático'}",
            "green",
        )

    def _print_permissions(self) -> None:
        table = Table("Herramienta", "Categoría", "Riesgo", "Decisión", box=None)
        manager = self.registry.permissions
        if manager is not None:
            for row in manager.rows(self.registry.tools()):
                table.add_row(*row)
        self.console.print(Panel(table, title=f"Permisos · modo {self.settings.permission_mode}", subtitle="/permisos allow|ask|deny HERRAMIENTA", border_style="magenta"))

    def _set_permission(self, command: str) -> None:
        parts = command.split()
        if len(parts) != 3 or parts[1].lower() not in {"allow", "ask", "deny", "default"}:
            raise ValueError("Usa /permisos allow|ask|deny|default HERRAMIENTA")
        decision = parts[1].lower()
        tool_name = parts[2]
        if self.registry.get(tool_name) is None:
            raise ValueError(f"Herramienta desconocida: {tool_name}")
        assert self.registry.permissions is not None
        self.registry.permissions.set_override(tool_name, decision)
        self.ui.notice(f"Permiso de {tool_name}: {decision}", "green")

    def _apply_permission_mode_overrides(self, mode: str) -> None:
        assert self.registry.permissions is not None
        if mode in {"advanced", "avanzado", "total"}:
            count = self.registry.permissions.set_all_overrides(
                self.registry.tools(),
                "allow",
            )
            self.ui.notice(
                f"Modo advanced activo: {count} herramientas quedaron en allow.",
                "green",
            )
            return
        if mode in {"safe", "seguro", "normal"}:
            self.registry.permissions.clear_overrides()
            self.ui.notice(
                "Modo safe activo: permisos personalizados limpiados y política segura restaurada.",
                "yellow",
            )
            return
        self.ui.notice("Configuración guardada y aplicada.", "green")

    def _print_tools(self) -> None:
        table = Table("Herramienta", "Categoría", "Descripción", box=None)
        for tool in sorted(self.registry.tools(), key=lambda item: (item.category, item.name)):
            table.add_row(tool.name, tool.category, tool.description)
        self.console.print(Panel(table, title="Herramientas", border_style="cyan"))

    def _print_memory(self) -> None:
        entries = self.memory.load_entries()
        table = Table("Clave", "Sujeto", "Atributo", "Valor", box=None)
        for key, entry in sorted(entries.items()):
            table.add_row(key, str(entry["subject"]), str(entry["attribute"]), str(entry["value"]))
        if not entries:
            table.add_row("-", "-", "-", "Sin recuerdos persistentes")
        self.console.print(Panel(table, title="Memoria", border_style="magenta"))

    def _print_plan(self) -> None:
        items = self.session_store.get_plan(self.session.id)
        table = Table("Estado", "Paso", box=None)
        labels = {"pending": "pendiente", "in_progress": "en curso", "completed": "completado"}
        for item in items:
            table.add_row(labels.get(item.get("status", ""), item.get("status", "")), item.get("step", ""))
        if not items:
            table.add_row("-", "No hay un plan activo")
        self.console.print(Panel(table, title="Plan", border_style="cyan"))

    def _resolve_cd_path(self, command: str) -> Path:
        raw_path = command[3:].strip()
        if wants_folder_picker(raw_path):
            selected = choose_folder("Elige la carpeta de trabajo para Jarvis")
            if selected is None:
                raise ValueError("Selección cancelada.")
            try:
                return resolve_allowed_path(str(selected), self.settings.allowed_roots)
            except ValueError as exc:
                allowed = ":".join(str(root) for root in self.settings.allowed_roots)
                raise ValueError(
                    f"{exc}\nAgrega esa carpeta con /config add-root RUTA "
                    f"o revisa las raíces actuales: {allowed}"
                ) from exc
        return resolve_allowed_path(raw_path, self.settings.allowed_roots)

    def _rename_current_session(self, title: str) -> None:
        clean_title = self.session_store.set_title(self.session.id, title)
        self.session = self.session_store.get(self.session.id)
        self.ui.notice(f"Título de sesión actualizado: {clean_title}", "green")

    def _print_sessions(self) -> None:
        table = Table("ID", "Actualizada", "Título", "Carpeta", box=None)
        for session in self.session_store.list():
            marker = "*" if session.id == self.session.id else " "
            table.add_row(f"{marker} {session.id}", session.updated_at, session.title, session.cwd)
        self.console.print(Panel(table, title="Sesiones", subtitle="/sesiones ID · /reanudar ID", border_style="cyan"))

    def _resolve_session(self, prefix: str) -> SessionRecord:
        matches = [session for session in self.session_store.list(100) if session.id.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError("El ID no existe o no es suficientemente específico.")
        return matches[0]


def _run_agent_with_escape(
    *,
    console: Console,
    agent: Agent,
    user_text: str,
) -> str | None:
    token = CancellationToken()
    result: dict[str, str | BaseException | None] = {"answer": None, "error": None}

    with RunDisplay(console) as display:
        def worker() -> None:
            try:
                result["answer"] = agent.run(
                    user_text,
                    on_status=display.update,
                    on_delta=display.delta,
                    cancellation_token=token,
                )
            except BaseException as exc:
                result["error"] = exc

        if not sys.stdin.isatty():
            worker()
        else:
            old_settings = termios.tcgetattr(sys.stdin)
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(worker)
            try:
                tty.setcbreak(sys.stdin.fileno())
                while not future.done():
                    readable, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if readable and sys.stdin.read(1) == "\x1b":
                        token.cancel()
                        display.update("Cancelando...")
                        try:
                            future.result(timeout=2)
                        except (FutureTimeout, BaseException):
                            pass
                        return None
                    time.sleep(0.01)
            finally:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                executor.shutdown(wait=False, cancel_futures=True)

    if isinstance(result["error"], OperationCancelled):
        return None
    if result["error"] is not None:
        raise result["error"]
    return str(result["answer"])


def _help_panel() -> Panel:
    table = Table.grid(padding=(0, 3))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column()
    rows = [
        ("/estado", "Modelo, sesión, carpeta, permisos y acciones pendientes."),
        ("/doctor", "Diagnóstico de LM Studio y dependencias."),
        ("/contexto", "Uso estimado de tokens y compactación."),
        ("/compactar", "Resume el historial conservando decisiones."),
        ("/sesiones", "Lista conversaciones persistentes."),
        ("/sesiones ID", "Cambia a una sesión por ID o prefijo."),
        ("/titulo TEXTO", "Renombra la sesión actual."),
        ("/nuevo", "Inicia una sesión nueva."),
        ("/reanudar ID", "Continúa una sesión anterior."),
        ("/cd", "Abre Finder para elegir carpeta de trabajo."),
        ("/cd RUTA", "Cambia la carpeta de trabajo escribiendo la ruta."),
        ("/plan", "Muestra el plan activo."),
        ("/deshacer", "Restaura el último cambio de archivo."),
        ("/memoria", "Muestra recuerdos semánticos persistentes."),
        ("/herramientas", "Lista capacidades disponibles."),
        ("/perfil MODO", "Cambia entre auto, assistant y coding."),
        ("/skills", "Lista instrucciones reutilizables instaladas."),
        ("/permisos", "Muestra y edita políticas por herramienta."),
        ("/config", "Abre el editor y aplica cambios en vivo."),
        ("/modelos", "Lista modelos disponibles del proveedor activo."),
        ("/modelo use NOMBRE", "Usa un modelo concreto del proveedor activo."),
        ("/modelo auto", "Vuelve a selección automática de modelo."),
        ("/proveedor", "Lista proveedores: lmstudio, gemini, openai, openrouter, ollama."),
        ("/proveedor use NOMBRE", "Cambia el proveedor de IA."),
        ("/voz on|off", "Activa o desactiva respuestas habladas."),
        ("/escuchar", "Escucha una petición iniciada con Jarvis."),
        ("/escuchar continuo", "Mantiene activo el modo por voz."),
        ("/changelogs", "Muestra cambios del proyecto."),
        ("/limpiar", "Limpia la consola."),
        ("/salir", "Cierra MacBrain."),
    ]
    for command, description in rows:
        table.add_row(command, description)
    return Panel(table, title="Ayuda", subtitle="Tab completa comandos · Esc cancela una ejecución", border_style="cyan")


def _config_panel(settings: Settings) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column()
    for key, value in config_rows(settings):
        table.add_row(key, value)
    return Panel(table, title="Configuración", subtitle="/config abre el editor interactivo", border_style="magenta")


def _config_editor(console: Console, settings: Settings) -> bool:
    console.print(_config_panel(settings))
    console.print("[dim]Enter conserva el valor actual. Los cambios se validan y aplican al terminar.[/dim]")
    values = {
        "MACBRAIN_ALLOWED_ROOTS": ":".join(str(root) for root in settings.allowed_roots),
        "MACBRAIN_PERMISSION_MODE": settings.permission_mode,
        "MACBRAIN_CONFIRM_WRITES": str(settings.confirm_writes).lower(),
        "MACBRAIN_MAX_HISTORY_MESSAGES": str(settings.max_history_messages),
        "MACBRAIN_MAX_CONTEXT_TOKENS": str(settings.max_context_tokens),
        "MACBRAIN_CONTEXT_RESERVE_TOKENS": str(settings.context_reserve_tokens),
        "MACBRAIN_AUTO_COMPACT": str(settings.auto_compact).lower(),
        "MACBRAIN_TOOL_PROTOCOL": settings.tool_protocol,
        "MACBRAIN_AGENT_PROFILE": settings.agent_profile,
        "LM_STUDIO_FAST_MODEL": settings.fast_model or "",
        "MACBRAIN_MAX_OUTPUT_CHARS": str(settings.max_output_chars),
        "MACBRAIN_COMMAND_TIMEOUT": str(settings.command_timeout),
        "MACBRAIN_SPEAK_RESPONSES": str(settings.speak_responses).lower(),
        "MACBRAIN_VOICE_NAME": settings.voice_name or "",
        "MACBRAIN_SPEECH_BACKEND": settings.speech_backend,
        "MACBRAIN_WHISPER_MODEL": str(settings.whisper_model_path),
        "MACBRAIN_ALLOW_ONLINE_SPEECH": str(settings.allow_online_speech).lower(),
        "MACBRAIN_ISOLATE_VISION": str(settings.isolate_vision).lower(),
    }
    changed: dict[str, str] = {}
    for key, label in CONFIG_FIELDS:
        answer = Prompt.ask(f"[bold cyan]{label}[/bold cyan]", default=values[key])
        if answer != values[key]:
            changed[key] = answer
    for key, value in changed.items():
        set_env_value(key, value)
    return bool(changed)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"--server", "server"}:
        from macbrain.server import run_socket_server
        Console().print("[bold green]Iniciando daemon MacBrain Unix Socket en /tmp/macbrain.sock...[/bold green]")
        try:
            run_socket_server()
        except KeyboardInterrupt:
            Console().print("[yellow]Servidor detenido por el usuario.[/yellow]")
        return

    try:
        MacBrainApp().run()
    except Exception as exc:
        Console().print(f"[bold red]No se pudo iniciar MacBrain:[/bold red] {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
