from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import threading
from typing import Any

from macbrain.agent import Agent
from macbrain.config import load_settings
from macbrain.llm import LMStudioClient
from macbrain.memory import MemoryStore
from macbrain.registry import build_registry
from macbrain.sessions import SessionContext, SessionStore
from macbrain.workspace import CheckpointStore


DEFAULT_SOCKET_PATH = Path("/tmp/macbrain.sock")


class MacBrainSocketServer:
    """Unix Domain Socket server allowing Raycast extensions, MenuBar apps or Swift scripts to interact with MacBrain."""

    def __init__(self, socket_path: Path | str = DEFAULT_SOCKET_PATH) -> None:
        self.socket_path = Path(socket_path)
        self.settings = load_settings()
        self.running = False
        self._server_sock: socket.socket | None = None
        self._lock = threading.Lock()

        # Initialize core runtime
        self.session_store = SessionStore(self.settings.state_dir / "state.db")
        self.session = self.session_store.latest() or self.session_store.create(Path.cwd().resolve())
        self.session_context = SessionContext(self.session_store, self.session.id)
        self.checkpoints = CheckpointStore(self.settings.state_dir / "state.db")
        self.checkpoints.set_session(self.session.id)
        self.memory = MemoryStore(self.settings.memory_path)
        self.llm = LMStudioClient(self.settings)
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
            profile=self.settings.agent_profile,
        )

    def start(self) -> None:
        """Starts the socket server listening for incoming connections."""
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

        self._server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server_sock.bind(str(self.socket_path))
        os.chmod(str(self.socket_path), 0o600)
        self._server_sock.listen(5)
        self.running = True

        try:
            while self.running:
                try:
                    conn, _ = self._server_sock.accept()
                except OSError:
                    break
                client_thread = threading.Thread(
                    target=self._handle_client, args=(conn,), daemon=True
                )
                client_thread.start()
        finally:
            self.stop()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            file_obj = conn.makefile("r", encoding="utf-8")
            writer = conn.makefile("w", encoding="utf-8")

            def send_msg(payload: dict[str, Any]) -> None:
                try:
                    writer.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    writer.flush()
                except Exception:
                    pass

            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except Exception as exc:
                    send_msg({"type": "error", "error": f"JSON inválido: {exc}"})
                    continue

                action = req.get("action", "prompt")
                if action == "ping":
                    send_msg({"type": "pong", "ok": True})
                elif action == "list_sessions":
                    sessions = self.session_store.list(limit=50)
                    send_msg({
                        "type": "sessions",
                        "ok": True,
                        "sessions": [
                            {"id": s.id, "title": s.title, "cwd": s.cwd, "created_at": s.created_at}
                            for s in sessions
                        ],
                    })
                elif action == "compact":
                    with self._lock:
                        summary = self.agent.compact()
                    send_msg({"type": "compact_done", "ok": True, "summary": summary})
                elif action == "prompt":
                    prompt_text = req.get("prompt", "").strip()
                    if not prompt_text:
                        send_msg({"type": "error", "error": "El prompt no puede estar vacío."})
                        continue

                    target_session_id = req.get("session_id")
                    with self._lock:
                        if target_session_id and target_session_id != self.session.id:
                            try:
                                record = self.session_store.get(target_session_id)
                                self.session = record
                                self.session_context.switch(record.id)
                                self.checkpoints.set_session(record.id)
                                self.agent.switch_session(record.id)
                            except ValueError:
                                pass

                        def _on_status(status_text: str) -> None:
                            send_msg({"type": "status", "status": status_text})

                        def _on_delta(delta_text: str) -> None:
                            send_msg({"type": "delta", "delta": delta_text})

                        try:
                            final_answer = self.agent.run(
                                prompt_text,
                                on_status=_on_status,
                                on_delta=_on_delta,
                            )
                            send_msg({"type": "final", "ok": True, "content": final_answer})
                        except Exception as exc:
                            send_msg({"type": "error", "error": str(exc)})
                else:
                    send_msg({"type": "error", "error": f"Acción desconocida: '{action}'"})

    def stop(self) -> None:
        self.running = False
        if self._server_sock:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass


def run_socket_server(socket_path: Path | str = DEFAULT_SOCKET_PATH) -> None:
    server = MacBrainSocketServer(socket_path)
    server.start()
