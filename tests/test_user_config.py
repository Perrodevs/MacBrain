from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from macbrain.config import Settings, load_settings
from macbrain.user_config import add_allowed_root, set_env_value


def _settings(root: Path) -> Settings:
    return Settings(
        base_url="http://127.0.0.1:1234/v1",
        api_key="test",
        model=None,
        allowed_roots=(root,),
        max_tool_steps=5,
        max_output_chars=12000,
        request_timeout=120.0,
        max_history_messages=20,
        max_context_chars=60000,
        max_response_tokens=None,
        memory_path=root / "memory.json",
        speak_responses=False,
        voice_name=None,
        permission_mode="safe",
        confirm_writes=True,
    )


class UserConfigTests(unittest.TestCase):
    def test_set_env_value_updates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("MACBRAIN_MAX_CONTEXT_CHARS=60000\n", encoding="utf-8")

            set_env_value("MACBRAIN_MAX_CONTEXT_CHARS", "100000", env_path)

            self.assertIn(
                "MACBRAIN_MAX_CONTEXT_CHARS=100000",
                env_path.read_text(encoding="utf-8"),
            )

    def test_add_allowed_root_requires_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            new_root = root / "Desktop"
            new_root.mkdir()
            env_path = root / ".env"

            added = add_allowed_root(str(new_root), _settings(root), env_path)

            self.assertEqual(added, new_root)
            self.assertIn(str(new_root), env_path.read_text(encoding="utf-8"))

    def test_load_settings_selects_gemini_provider(self) -> None:
        env = {
            "MACBRAIN_PROVIDER": "gemini",
            "GEMINI_API_KEY": "test-gemini",
            "GEMINI_MODEL": "gemini-test",
            "MACBRAIN_ALLOWED_ROOTS": str(Path(tempfile.gettempdir()).resolve()),
        }
        with patch.dict("os.environ", env, clear=False):
            settings = load_settings()

        self.assertEqual(settings.provider, "gemini")
        self.assertEqual(settings.api_key, "test-gemini")
        self.assertEqual(settings.model, "gemini-test")
        self.assertEqual(
            settings.base_url,
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )


if __name__ == "__main__":
    unittest.main()
