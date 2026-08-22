from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Callable

from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text


COMMANDS = [
    "/ayuda", "/estado", "/doctor", "/modelos", "/modelo", "/proveedor", "/contexto", "/compactar",
    "/config", "/permisos", "/herramientas", "/perfil", "/skills", "/memoria", "/plan",
    "/sesiones", "/nuevo", "/reanudar", "/cd", "/deshacer", "/voz",
    "/escuchar", "/changelogs", "/limpiar", "/salir",
]


class TerminalUI:
    def __init__(
        self,
        console: Console,
        history_path: Path,
        status_provider: Callable[[], str],
    ) -> None:
        self.console = console
        self._status_provider = status_provider
        self._prompt_session = None
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
            from prompt_toolkit.completion import FuzzyWordCompleter
            from prompt_toolkit.history import FileHistory
            from prompt_toolkit.styles import Style

            history_path.parent.mkdir(parents=True, exist_ok=True)
            self._prompt_session = PromptSession(
                history=FileHistory(str(history_path)),
                completer=FuzzyWordCompleter(COMMANDS, WORD=True),
                auto_suggest=AutoSuggestFromHistory(),
                complete_while_typing=False,
                style=Style.from_dict({
                    "prompt": "bold #5fd7af",
                    "bottom-toolbar": "bg:#20242b #a8b3c2",
                }),
            )
        except ImportError:
            self._prompt_session = None

    def ask(self) -> str:
        if self._prompt_session is not None:
            return self._prompt_session.prompt(
                [("class:prompt", "Tú  ")],
                bottom_toolbar=lambda: self._status_provider(),
            ).strip()
        from rich.prompt import Prompt

        return Prompt.ask("\n[bold green]Tú[/bold green]").strip()

    def answer(self, text: str, agent_name: str = "MacBrain") -> None:
        self.console.print()
        self.console.print(Text(agent_name, style="bold cyan"))
        self.console.print(Markdown(text))

    def notice(self, text: str, style: str = "cyan") -> None:
        self.console.print(Text(text, style=style))


class RunDisplay:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.started = time.monotonic()
        self.current = "Pensando..."
        self.steps: list[str] = []
        self._status = console.status(self._render(), spinner="dots")

    def __enter__(self) -> "RunDisplay":
        self._status.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._status.stop()

    def update(self, message: str) -> None:
        clean = message.strip()
        if clean and clean != self.current:
            if self.current and self.current != "Pensando...":
                self.steps.append(self.current.rstrip("."))
            self.current = clean
        self._status.update(self._render())

    def delta(self, _text: str) -> None:
        if self.current == "Pensando...":
            self.current = "Redactando respuesta..."
        self._status.update(self._render())

    def _render(self) -> str:
        elapsed = time.monotonic() - self.started
        return f"[bold cyan]{self.current}[/bold cyan] [dim]{elapsed:0.1f}s · Esc cancela[/dim]"
