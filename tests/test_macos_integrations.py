from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from macbrain.config import Settings
from macbrain.tools.macos import make_macos_tools


def _settings(root: Path) -> Settings:
    return Settings(
        base_url="http://127.0.0.1:1234/v1",
        api_key="test",
        model="test",
        allowed_roots=(root,),
        max_tool_steps=5,
        max_output_chars=12000,
        request_timeout=10,
        max_history_messages=20,
        max_context_chars=60000,
        max_response_tokens=None,
        memory_path=root / "memory.json",
        speak_responses=False,
        voice_name=None,
        permission_mode="safe",
        confirm_writes=True,
        state_dir=root / ".macbrain",
    )


class MacOSIntegrationsTests(unittest.TestCase):
    def test_macos_tools_registered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = {t.name: t for t in make_macos_tools(_settings(Path(tmp).resolve()))}
            self.assertIn("run_apple_shortcut", tools)
            self.assertIn("list_apple_shortcuts", tools)
            self.assertIn("create_macos_reminder", tools)
            self.assertIn("list_macos_reminders", tools)
            self.assertIn("create_calendar_event", tools)

    @patch("platform.system", return_value="Darwin")
    @patch("macbrain.tools.macos.run_command")
    def test_run_apple_shortcut(self, mock_run, _mock_platform) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "Shortcut Finished OK"
        mock_run.return_value = mock_result

        with tempfile.TemporaryDirectory() as tmp:
            tools = {t.name: t for t in make_macos_tools(_settings(Path(tmp).resolve()))}
            res = tools["run_apple_shortcut"].handler(shortcut_name="Morning Routine", input_text="Start")
            self.assertTrue(res.ok)
            self.assertEqual(res.output["shortcut"], "Morning Routine")
            mock_run.assert_called_once()
            args = mock_run.call_args[0][0]
            self.assertEqual(args, ["shortcuts", "run", "Morning Routine", "-i", "Start"])

    @patch("platform.system", return_value="Darwin")
    @patch("macbrain.tools.macos.run_command")
    def test_create_macos_reminder(self, mock_run, _mock_platform) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_run.return_value = mock_result

        with tempfile.TemporaryDirectory() as tmp:
            tools = {t.name: t for t in make_macos_tools(_settings(Path(tmp).resolve()))}
            res = tools["create_macos_reminder"].handler(title="Comprar café", notes="Grano arábica")
            self.assertTrue(res.ok)
            self.assertEqual(res.output["created"], "Comprar café")


if __name__ == "__main__":
    unittest.main()
