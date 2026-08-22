from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from macbrain.file_dialog import choose_folder, wants_folder_picker


class FileDialogTests(unittest.TestCase):
    def test_wants_folder_picker_accepts_human_aliases(self) -> None:
        self.assertTrue(wants_folder_picker(""))
        self.assertTrue(wants_folder_picker("ruta"))
        self.assertTrue(wants_folder_picker(" seleccionar ruta "))
        self.assertTrue(wants_folder_picker("abrir   finder"))
        self.assertFalse(wants_folder_picker("~/Desktop"))

    def test_choose_folder_returns_selected_path(self) -> None:
        completed = Mock(returncode=0, stdout="/Users/example/Desktop\n", stderr="")

        with patch("platform.system", return_value="Darwin"):
            with patch("subprocess.run", return_value=completed) as run:
                selected = choose_folder("Elige")

        self.assertEqual(selected, Path("/Users/example/Desktop").resolve())
        args = run.call_args.args[0]
        self.assertEqual(args[0], "osascript")
        self.assertIn("choose folder", args[2])

    def test_choose_folder_returns_none_when_user_cancels(self) -> None:
        completed = Mock(returncode=1, stdout="", stderr="User canceled.")

        with patch("platform.system", return_value="Darwin"):
            with patch("subprocess.run", return_value=completed):
                selected = choose_folder("Elige")

        self.assertIsNone(selected)


if __name__ == "__main__":
    unittest.main()
