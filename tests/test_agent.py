from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from macbrain.agent import Agent, _tool_status
from macbrain.memory import MemoryStore
from macbrain.models import ToolResult


class FakeLlm:
    def complete_json(self, messages: list[dict[str, str]]) -> dict[str, str]:
        self.messages = messages
        return {"type": "final", "message": "ok"}


class FakeRegistry:
    def schemas(self) -> list[dict[str, object]]:
        return []

    def execute(self, _name: str, _arguments: dict[str, object]) -> ToolResult:
        return ToolResult(False, None, "No tools")


class AgentContextTests(unittest.TestCase):
    def test_history_is_limited_after_remembering(self) -> None:
        agent = Agent(
            llm=FakeLlm(),
            registry=FakeRegistry(),
            max_history_messages=2,
        )

        agent.run("uno")
        agent.run("dos")

        self.assertEqual(len(agent.history), 2)
        self.assertEqual(agent.history[0]["role"], "user")
        self.assertEqual(agent.history[0]["content"], "dos")

    def test_build_messages_respects_context_char_budget(self) -> None:
        agent = Agent(
            llm=FakeLlm(),
            registry=FakeRegistry(),
            max_history_messages=10,
            max_context_chars=4000,
        )
        agent.history = [
            {"role": "user", "content": "x" * 5000},
            {"role": "assistant", "content": "y" * 5000},
        ]

        messages = agent._build_messages("hola")

        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["content"], "hola")
        self.assertEqual(len(messages), 2)

    def test_memory_keeps_human_and_agent_identity_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            memory = MemoryStore(Path(tmp) / "memory.json")
            memory.remember(
                "human_user.name",
                "Pollo",
                subject="human_user",
                attribute="name",
            )
            memory.remember(
                "macbrain_agent.name",
                "Jarvis",
                subject="macbrain_agent",
                attribute="name",
            )

            self.assertEqual(memory.load()["human_user.name"], "Pollo")
            self.assertEqual(memory.load()["macbrain_agent.name"], "Jarvis")

    def test_memory_persists_between_agent_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "memory.json"
            first = Agent(
                llm=FakeLlm(),
                registry=FakeRegistry(),
                memory=MemoryStore(memory_path),
            )
            first.memory.remember(
                "human_user.name",
                "Pollo",
                subject="human_user",
                attribute="name",
            )

            second = Agent(
                llm=FakeLlm(),
                registry=FakeRegistry(),
                memory=MemoryStore(memory_path),
            )
            messages = second._build_messages("como me llamo?")

            memory_messages = [
                message["content"]
                for message in messages
                if "Memoria persistente" in message["content"]
            ]
            self.assertEqual(len(memory_messages), 1)
            self.assertIn("human_user.name: Pollo", memory_messages[0])

    def test_status_for_camera_tool_is_specific(self) -> None:
        self.assertEqual(_tool_status("activate_camera_face_detection"), "Accediendo a cámara...")

    def test_compaction_never_loses_initial_user_instruction(self) -> None:
        class DummyLlm:
            def complete_text(self, messages, cancellation_token=None):
                return "Resumen acumulado de pasos 2 al 12"

            @staticmethod
            def estimate_tokens(val):
                return 10

        agent = Agent(
            llm=DummyLlm(),
            registry=FakeRegistry(),
            max_history_messages=50,
            max_context_tokens=16000,
        )

        # First message: initial goal
        agent.history.append({"role": "user", "content": "Objetivo original: Desarrollar feature X"})
        agent.history.append({"role": "assistant", "content": "Entendido, empezando feature X"})

        # Subsequent intermediate messages
        for i in range(12):
            agent.history.append({"role": "user", "content": f"Paso {i}: inspeccionando archivo_{i}.py"})
            agent.history.append({"role": "assistant", "content": f"Resultado paso {i}: ok"})

        self.assertEqual(len(agent.history), 26)

        # Trigger compaction
        summary = agent.compact()
        self.assertEqual(summary, "Resumen acumulado de pasos 2 al 12")
        self.assertEqual(len(agent.history), 8)

        # Check build_messages structure
        messages = agent._build_messages("Siguiente paso")
        
        # 1. System Prompt
        self.assertEqual(messages[0]["role"], "system")
        
        # 2. Initial user goal
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Objetivo principal / Instrucción inicial", messages[1]["content"])
        self.assertIn("Objetivo original: Desarrollar feature X", messages[1]["content"])

        # 3. Intermediate Summary
        self.assertEqual(messages[2]["role"], "system")
        self.assertIn("Resumen de conversación y progreso anterior", messages[2]["content"])

        # 4. Recent history (8 messages)
        recent_chunk = messages[3:-1]
        self.assertEqual(len(recent_chunk), 8)

        # 5. Current user text
        self.assertEqual(messages[-1]["role"], "user")
        self.assertEqual(messages[-1]["content"], "Siguiente paso")


if __name__ == "__main__":
    unittest.main()
