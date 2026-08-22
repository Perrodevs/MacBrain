from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from macbrain.agent import Agent
from macbrain.cancellation import CancellationToken, OperationCancelled
from macbrain.config import Settings
from macbrain.llm import (
    ContextWindowExceeded,
    LMStudioClient,
    _parse_context_window_error,
    _sort_gemini_models,
)
from macbrain.memory import MemoryStore
from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk
from macbrain.permissions import PermissionManager
from macbrain.registry import ToolRegistry, build_registry
from macbrain.sessions import SessionContext, SessionStore
from macbrain.subprocess_utils import CommandResult
from macbrain.tools.agent_state import make_agent_state_tools
from macbrain.tools.memory import make_memory_tools
from macbrain.voice import _recognize_whisper_cpp
from macbrain.workspace import CheckpointStore


def _settings(root: Path, **overrides: object) -> Settings:
    values = {
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key": "test",
        "model": "test-model",
        "allowed_roots": (root,),
        "max_tool_steps": 8,
        "max_output_chars": 12000,
        "request_timeout": 10.0,
        "max_history_messages": 40,
        "max_context_chars": 60000,
        "max_response_tokens": None,
        "memory_path": root / "memory.json",
        "speak_responses": False,
        "voice_name": None,
        "permission_mode": "safe",
        "confirm_writes": True,
        "state_dir": root / ".macbrain",
        "max_context_tokens": 16000,
        "context_reserve_tokens": 2048,
        "auto_compact": False,
        "tool_protocol": "auto",
        "command_timeout": 10,
        "isolate_vision": False,
        "speech_backend": "auto",
        "allow_online_speech": False,
    }
    values.update(overrides)
    return Settings(**values)


class SequencedLlm:
    def __init__(self, decisions: list[dict[str, object] | BaseException]) -> None:
        self.decisions = list(decisions)

    def complete(self, _messages, _tools, **_kwargs):
        decision = self.decisions.pop(0)
        if isinstance(decision, BaseException):
            raise decision
        return decision

    @staticmethod
    def estimate_tokens(value) -> int:
        return max(1, len(str(value)) // 4)


class MockHttpResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


class RuntimePermissionTests(unittest.TestCase):
    def test_model_cannot_spoof_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            calls: list[bool] = []

            def sensitive(confirm: bool = False) -> ToolResult:
                calls.append(confirm)
                return ToolResult(True, {"confirmed": confirm})

            tool = Tool(
                name="sensitive",
                description="test",
                parameters={
                    "type": "object",
                    "properties": {"confirm": {"type": "boolean"}},
                },
                handler=sensitive,
                risk=ToolRisk.SENSITIVE,
                confirmation=ConfirmationMode.ALWAYS,
            )
            registry = ToolRegistry([tool], PermissionManager(_settings(root)))

            pending = registry.execute("sensitive", {"confirm": True})
            self.assertFalse(pending.ok)
            self.assertTrue(pending.output["needs_confirmation"])
            self.assertEqual(calls, [])

            allowed = registry.execute(
                "sensitive", {"confirm": False}, user_confirmed=True
            )
            self.assertTrue(allowed.ok)
            self.assertEqual(calls, [True])

    def test_safe_mode_really_asks_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            registry = build_registry(_settings(root), MemoryStore(root / "memory.json"))
            result = registry.execute(
                "create_text_file",
                {"path": str(root / "hello.txt"), "content": "hello"},
            )
            self.assertFalse(result.ok)
            self.assertTrue(result.output["needs_confirmation"])
            self.assertFalse((root / "hello.txt").exists())

    def test_advanced_mode_can_allow_all_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            registry = build_registry(_settings(root), MemoryStore(root / "memory.json"))
            assert registry.permissions is not None

            count = registry.permissions.set_all_overrides(
                registry.tools(),
                "allow",
            )

            self.assertGreater(count, 0)
            decisions = {
                row[0]: row[3]
                for row in registry.permissions.rows(registry.tools())
            }
            self.assertEqual(set(decisions.values()), {"allow"})

    def test_clearing_permission_overrides_restores_safe_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            registry = build_registry(_settings(root), MemoryStore(root / "memory.json"))
            assert registry.permissions is not None
            registry.permissions.set_all_overrides(registry.tools(), "allow")

            registry.permissions.clear_overrides()

            decisions = {
                row[0]: row[3]
                for row in registry.permissions.rows(registry.tools())
            }
            self.assertEqual(decisions["create_text_file"], "ask")
            self.assertEqual(decisions["run_workspace_command"], "ask")
            self.assertEqual(decisions["list_directory"], "allow")

    def test_memory_schema_requires_semantic_subjects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            memory = MemoryStore(Path(tmp) / "memory.json")
            tool = next(item for item in make_memory_tools(memory) if item.name == "remember_fact")
            parameters = tool.openai_schema()["function"]["parameters"]

            self.assertNotIn("key", parameters["properties"])
            self.assertIn("human_user", parameters["properties"]["subject"]["enum"])
            self.assertIn("macbrain_agent", parameters["properties"]["subject"]["enum"])
            self.assertEqual(
                set(parameters["required"]),
                {"value", "subject", "attribute"},
            )


class VoiceRuntimeTests(unittest.TestCase):
    def test_whisper_cpp_receives_wav_and_cleans_temporary_file(self) -> None:
        class FakeAudio:
            def __init__(self) -> None:
                self.conversion: tuple[int, int] | None = None

            def get_wav_data(self, *, convert_rate: int, convert_width: int) -> bytes:
                self.conversion = (convert_rate, convert_width)
                return b"RIFFtest"

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ggml-base.bin"
            model.write_bytes(b"model")
            audio = FakeAudio()
            result = CommandResult(0, "  Jarvis abre Spotify  ", "")

            with patch("macbrain.voice.run_command", return_value=result) as command:
                transcript = _recognize_whisper_cpp(audio, model, "/opt/homebrew/bin/whisper-cli")

            argv = command.call_args.args[0]
            temporary_wav = Path(argv[4])
            self.assertEqual(transcript, "Jarvis abre Spotify")
            self.assertEqual(audio.conversion, (16000, 2))
            self.assertEqual(argv[:4], ["/opt/homebrew/bin/whisper-cli", "-m", str(model), "-f"])
            self.assertFalse(temporary_wav.exists())


class AgentRuntimeTests(unittest.TestCase):
    def test_context_overflow_compacts_and_retries_with_real_limit(self) -> None:
        llm = SequencedLlm(
            [
                ContextWindowExceeded(
                    "demasiado contexto",
                    prompt_tokens=9764,
                    context_size=8192,
                ),
                {"type": "final", "message": "recuperado"},
            ]
        )
        agent = Agent(
            llm=llm,
            registry=ToolRegistry([]),
            max_context_tokens=16000,
            auto_compact=False,
        )
        agent.history = [
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"turno {index}"}
            for index in range(10)
        ]

        answer = agent.run("continúa")

        self.assertEqual(answer, "recuperado")
        self.assertEqual(agent.max_context_tokens, 8192)
        self.assertTrue(agent.summary)

    def test_pending_action_is_bound_to_exact_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _settings(root)
            sessions = SessionStore(settings.state_dir / "state.db")
            session = sessions.create(root)
            context = SessionContext(sessions, session.id)
            checkpoints = CheckpointStore(settings.state_dir / "state.db")
            checkpoints.set_session(session.id)
            registry = build_registry(
                settings,
                MemoryStore(settings.memory_path),
                checkpoints,
                context,
            )
            llm = SequencedLlm(
                [
                    {
                        "type": "tools",
                        "calls": [
                            {
                                "tool": "create_text_file",
                                "arguments": {
                                    "path": str(root / "hello.txt"),
                                    "content": "hello",
                                },
                            }
                        ],
                    },
                    {"type": "final", "message": "Archivo creado y verificado."},
                ]
            )
            agent = Agent(
                llm=llm,
                registry=registry,
                memory=MemoryStore(settings.memory_path),
                session_store=sessions,
                session_id=session.id,
                auto_compact=False,
            )

            question = agent.run("crea hello.txt")
            self.assertIn("hello.txt", question)
            self.assertFalse((root / "hello.txt").exists())
            answer = agent.run("sí")
            self.assertEqual(answer, "Archivo creado y verificado.")
            self.assertEqual((root / "hello.txt").read_text(), "hello")

    def test_cancelled_run_does_not_mutate_history(self) -> None:
        llm = SequencedLlm([{"type": "final", "message": "tarde"}])
        registry = ToolRegistry([])
        agent = Agent(llm=llm, registry=registry)
        token = CancellationToken()
        token.cancel()

        with self.assertRaises(OperationCancelled):
            agent.run("hola", cancellation_token=token)
        self.assertEqual(agent.history, [])

    def test_sessions_restore_history_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sessions = SessionStore(root / "state.db")
            session = sessions.create(root)
            first = Agent(
                llm=SequencedLlm([{"type": "final", "message": "respuesta"}]),
                registry=ToolRegistry([]),
                session_store=sessions,
                session_id=session.id,
            )
            first.run("pregunta")

            second = Agent(
                llm=SequencedLlm([{"type": "final", "message": "otra"}]),
                registry=ToolRegistry([]),
                session_store=sessions,
                session_id=session.id,
            )
            self.assertEqual(second.history[-2]["content"], "pregunta")
            self.assertEqual(second.history[-1]["content"], "respuesta")

    def test_session_summary_boundary_only_restores_unsummarized_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sessions = SessionStore(root / "state.db")
            session = sessions.create(root)
            for index in range(10):
                sessions.append_message(session.id, "user", f"mensaje {index}")

            sessions.set_summary(session.id, "resumen acumulado", keep_recent=2)

            context = sessions.load_context_messages(session.id)
            self.assertEqual(
                [message["content"] for message in context],
                ["mensaje 8", "mensaje 9"],
            )

    def test_session_title_can_be_renamed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sessions = SessionStore(root / "state.db")
            session = sessions.create(root)

            title = sessions.set_title(session.id, "  Proyecto Jarvis   avanzado  ")

            self.assertEqual(title, "Proyecto Jarvis avanzado")
            self.assertEqual(sessions.get(session.id).title, "Proyecto Jarvis avanzado")

    def test_rename_session_tool_updates_current_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sessions = SessionStore(root / "state.db")
            session = sessions.create(root)
            context = SessionContext(sessions, session.id)
            tool = next(item for item in make_agent_state_tools(context) if item.name == "rename_session")

            result = tool.handler(title="Memoria y permisos")

            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.output["title"], "Memoria y permisos")
            self.assertEqual(sessions.get(session.id).title, "Memoria y permisos")


class LlmRuntimeTests(unittest.TestCase):
    def test_lm_studio_context_error_is_parsed(self) -> None:
        error = _parse_context_window_error(
            "request (9764 tokens) exceeds the available context size (8192 tokens)"
        )

        self.assertIsNotNone(error)
        assert error is not None
        self.assertEqual(error.prompt_tokens, 9764)
        self.assertEqual(error.context_size, 8192)

    def test_gemini_model_catalog_uses_models_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _settings(
                root,
                provider="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="gemini-key",
                model=None,
            )
            payload = {
                "models": [
                    {
                        "name": "models/gemini-test",
                        "displayName": "Gemini Test",
                        "inputTokenLimit": 1234,
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/embed-test",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ]
            }
            response = MockHttpResponse(payload)

            with patch("httpx.get", return_value=response):
                catalog = LMStudioClient(settings).model_catalog()

            self.assertEqual(catalog[0]["id"], "gemini-test")
            self.assertEqual(catalog[0]["name"], "Gemini Test")
            self.assertEqual(catalog[0]["context_length"], 1234)
            self.assertEqual(len(catalog), 1)

    def test_gemini_model_catalog_hides_unavailable_legacy_models(self) -> None:
        catalog = _sort_gemini_models(
            [
                {"id": "gemini-2.5-flash", "name": "old"},
                {"id": "gemini-flash-latest", "name": "latest"},
                {"id": "gemini-3.5-flash", "name": "new"},
            ]
        )

        ids = [item["id"] for item in catalog]
        self.assertNotIn("gemini-2.5-flash", ids)
        self.assertEqual(ids[0], "gemini-flash-latest")

    def test_openrouter_model_catalog_reads_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _settings(
                root,
                provider="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key="router-key",
                model=None,
            )
            response = MockHttpResponse(
                {"data": [{"id": "openai/test", "name": "Test", "context_length": 999}]}
            )

            with patch("httpx.get", return_value=response):
                catalog = LMStudioClient(settings).model_catalog()

            self.assertEqual(catalog[0]["id"], "openai/test")
            self.assertEqual(catalog[0]["context_length"], 999)

    def test_ollama_model_catalog_reads_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _settings(
                root,
                provider="ollama",
                base_url="http://127.0.0.1:11434/v1",
                api_key="ollama",
                model=None,
            )
            response = MockHttpResponse(
                {"models": [{"name": "llama3:latest", "model": "llama3:latest", "size": 10}]}
            )

            with patch("httpx.get", return_value=response):
                catalog = LMStudioClient(settings).model_catalog()

            self.assertEqual(catalog[0]["id"], "llama3:latest")
            self.assertEqual(catalog[0]["source"], "ollama")

    def test_bpe_token_estimator_accurate_counting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _settings(root)
            client = LMStudioClient(settings)

            # Test string token counting
            text = "Hola mundo, este es un test de tokenización con Tiktoken y BPE en MacBrain."
            token_count = client.estimate_tokens(text)
            self.assertGreater(token_count, 5)
            self.assertLess(token_count, 35)

            # Test list/dict counting
            messages = [
                {"role": "system", "content": "Eres un asistente útil."},
                {"role": "user", "content": "Escribe un script en Python."},
            ]
            msg_tokens = client.estimate_tokens(messages)
            self.assertGreater(msg_tokens, 10)

    def test_risky_build_commands_force_ask_even_in_advanced_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            registry = build_registry(_settings(root), MemoryStore(root / "memory.json"))
            assert registry.permissions is not None
            # Set advanced mode (all allowed)
            registry.permissions.set_all_overrides(registry.tools(), "allow")

            tool = registry.get("run_workspace_command")
            self.assertIsNotNone(tool)
            assert tool is not None

            # 1. Risky: npx dynamic execution -> MUST force 'ask'
            npx_check = registry.permissions.check(tool, {"command": ["npx", "rimraf", "node_modules"]})
            self.assertEqual(npx_check.decision.value, "ask")
            self.assertIn("npx", npx_check.reason)

            # 2. Risky: make deploy (opaque target) -> MUST force 'ask'
            make_check = registry.permissions.check(tool, {"command": ["make", "deploy"]})
            self.assertEqual(make_check.decision.value, "ask")
            self.assertIn("Makefile", make_check.reason)

            # 3. Risky: cargo run (arbitrary binary) -> MUST force 'ask'
            cargo_check = registry.permissions.check(tool, {"command": ["cargo", "run", "--bin", "app"]})
            self.assertEqual(cargo_check.decision.value, "ask")
            self.assertIn("cargo", cargo_check.reason)

            # 4. Risky: npm install -> MUST force 'ask'
            npm_check = registry.permissions.check(tool, {"command": ["npm", "install", "malicious-pkg"]})
            self.assertEqual(npm_check.decision.value, "ask")

            # 5. Safe standard test: cargo test -> allowed under advanced override
            safe_check = registry.permissions.check(tool, {"command": ["cargo", "test"]})
            self.assertEqual(safe_check.decision.value, "allow")

    def test_mlx_model_catalog_and_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _settings(
                root,
                provider="mlx",
                base_url="mlx://local",
                api_key="mlx-local",
                model="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
            )
            client = LMStudioClient(settings)
            catalog = client.model_catalog()

            self.assertGreater(len(catalog), 0)
            self.assertEqual(catalog[0]["id"], "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit")
            self.assertEqual(catalog[0]["source"], "mlx")
            self.assertEqual(client.resolve_model(), "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit")


if __name__ == "__main__":
    unittest.main()
