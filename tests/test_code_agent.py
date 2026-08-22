from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from macbrain.config import Settings
from macbrain.indexing import WorkspaceIndex
from macbrain.tools.code import make_code_tools
from macbrain.workspace import CheckpointStore


def _settings(root: Path) -> Settings:
    return Settings(
        base_url="http://127.0.0.1:1234/v1",
        api_key="test",
        model="test",
        allowed_roots=(root,),
        max_tool_steps=8,
        max_output_chars=12000,
        request_timeout=10,
        max_history_messages=40,
        max_context_chars=60000,
        max_response_tokens=None,
        memory_path=root / "memory.json",
        speak_responses=False,
        voice_name=None,
        permission_mode="safe",
        confirm_writes=True,
        state_dir=root / ".macbrain",
    )


class CodingToolTests(unittest.TestCase):
    def test_preview_edit_checkpoint_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "app.py"
            path.write_text("print('old')\n", encoding="utf-8")
            checkpoints = CheckpointStore(root / "state.db")
            checkpoints.set_session("test")
            tools = {tool.name: tool for tool in make_code_tools(_settings(root), checkpoints)}
            edits = [{"old_text": "'old'", "new_text": "'new'"}]

            preview = tools["preview_text_edits"].handler(path=str(path), edits=edits)
            self.assertTrue(preview.ok)
            self.assertIn("-print('old')", preview.output["diff"])
            changed = tools["apply_text_edits"].handler(path=str(path), edits=edits)
            self.assertTrue(changed.ok)
            self.assertEqual(path.read_text(), "print('new')\n")
            undone = tools["undo_last_file_change"].handler()
            self.assertTrue(undone.ok)
            self.assertEqual(path.read_text(), "print('old')\n")

    def test_workspace_index_finds_nested_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            nested = root / "src"
            nested.mkdir()
            (nested / "service.py").write_text("def calculate_total():\n    return 42\n")
            index = WorkspaceIndex(root / "state.db")

            report = index.refresh(root)
            result = index.search("calculate_total", root)

            self.assertGreaterEqual(report["indexed_files"], 1)
            self.assertEqual(result["count"], 1)
            self.assertEqual(result["matches"][0]["relative_path"], "src/service.py")

    def test_workspace_index_fts5_trigram_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "main.py").write_text("def run_pipeline():\n    print('executing')\n")
            (root / "utils.py").write_text("class PipelineHelper:\n    pass\n")

            index = WorkspaceIndex(root / "fts_index.db")
            index.refresh(root)

            # Test FTS5 trigram substring matching
            res1 = index.search("pipeline", root)
            self.assertEqual(res1["count"], 2)

            res2 = index.search("PipelineHelper", root)
            self.assertEqual(res2["count"], 1)
            self.assertEqual(res2["matches"][0]["relative_path"], "utils.py")

            # Test deletion sync
            (root / "utils.py").unlink()
            index.refresh(root)

            res3 = index.search("PipelineHelper", root)
            self.assertEqual(res3["count"], 0)


if __name__ == "__main__":
    unittest.main()
