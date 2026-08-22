from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from macbrain.safety import (
    SafetyError,
    resolve_allowed_path,
    validate_app_name,
    validate_safe_url,
    validate_volume,
)


class SafetyTests(unittest.TestCase):
    def test_path_inside_allowed_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            child = root / "project"
            child.mkdir()
            result = resolve_allowed_path(str(child), [root])
            self.assertEqual(result, child.resolve())

    def test_path_outside_allowed_root(self) -> None:
        with tempfile.TemporaryDirectory() as allowed_tmp:
            with tempfile.TemporaryDirectory() as outside_tmp:
                allowed = Path(allowed_tmp).resolve()
                outside = Path(outside_tmp).resolve()
                with self.assertRaises(SafetyError):
                    resolve_allowed_path(str(outside), [allowed])

    def test_valid_app_name(self) -> None:
        self.assertEqual(
            validate_app_name("Visual Studio Code"),
            "Visual Studio Code",
        )

    def test_invalid_app_name(self) -> None:
        with self.assertRaises(SafetyError):
            validate_app_name("../../bin/sh")

    def test_valid_volume(self) -> None:
        self.assertEqual(validate_volume("42"), 42)

    def test_invalid_volume(self) -> None:
        with self.assertRaises(SafetyError):
            validate_volume(101)

    def test_valid_safe_url(self) -> None:
        self.assertEqual(validate_safe_url("https://example.com/docs"), "https://example.com/docs")

    def test_invalid_safe_url(self) -> None:
        with self.assertRaises(SafetyError):
            validate_safe_url("file:///etc/passwd")


if __name__ == "__main__":
    unittest.main()
