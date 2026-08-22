from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from macbrain.config import Settings
from macbrain.registry import build_registry
from macbrain.memory import MemoryStore
from macbrain.tools.files import make_file_tools
from macbrain.tools.vision import (
    WINDOW_NAME,
    _close_camera_window,
    _frame_brightness,
    _load_face_classifier,
    make_vision_tools,
)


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


class FileToolTests(unittest.TestCase):
    def test_list_directory_recursive_includes_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            nested = root / "Project" / "app"
            nested.mkdir(parents=True)
            readme = root / "Project" / "README.md"
            module = nested / "main.py"
            readme.write_text("# Demo\n", encoding="utf-8")
            module.write_text("print('hi')\n", encoding="utf-8")

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["list_directory"].handler(
                path=str(root),
                recursive=True,
                max_depth=4,
            )

            self.assertTrue(result.ok, result.error)
            relative_paths = {
                entry["relative_path"]
                for entry in result.output["entries"]
            }
            self.assertIn("Project/README.md", relative_paths)
            self.assertIn("Project/app/main.py", relative_paths)

    def test_analyze_directory_finds_markers_in_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            nested = root / "DesktopFolder" / "service"
            nested.mkdir(parents=True)
            (nested / "requirements.txt").write_text("openai\n", encoding="utf-8")

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["analyze_directory"].handler(path=str(root), max_depth=5)

            self.assertTrue(result.ok, result.error)
            relative_paths = {
                entry["relative_path"]
                for entry in result.output["notable_files"]
            }
            self.assertIn("DesktopFolder/service/requirements.txt", relative_paths)

    def test_get_path_info_does_not_fake_directory_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "Folder"
            folder.mkdir()

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["get_path_info"].handler(path=str(folder))

            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.output["kind"], "directory")
            self.assertIsNone(result.output["size_bytes"])
            self.assertIn("size_note", result.output)

    def test_create_text_file_writes_inside_allowed_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target = root / "hello.py"

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["create_text_file"].handler(
                path=str(target),
                content='print("hello")\n',
            )

            self.assertTrue(result.ok, result.error)
            self.assertEqual(target.read_text(encoding="utf-8"), 'print("hello")\n')

    def test_create_text_file_refuses_overwrite_without_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target = root / "hello.py"
            target.write_text("old\n", encoding="utf-8")

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["create_text_file"].handler(
                path=str(target),
                content="new\n",
            )

            self.assertFalse(result.ok)
            self.assertEqual(target.read_text(encoding="utf-8"), "old\n")

    def test_move_to_trash_moves_file_to_recoverable_location(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            trash = root / ".Trash"
            target = root / "hello.txt"
            target.write_text("hola\n", encoding="utf-8")

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            with patch.dict("os.environ", {"MACBRAIN_TRASH_DIR": str(trash)}):
                result = tools["move_to_trash"].handler(path=str(target))

            self.assertTrue(result.ok, result.error)
            self.assertFalse(target.exists())
            trashed_path = Path(result.output["trashed_path"])
            self.assertTrue(trashed_path.exists())
            self.assertEqual(trashed_path.read_text(encoding="utf-8"), "hola\n")
            self.assertTrue(result.output["recoverable"])

    def test_move_to_trash_refuses_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target = root / "real.txt"
            link = root / "link.txt"
            target.write_text("hola\n", encoding="utf-8")
            link.symlink_to(target)

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["move_to_trash"].handler(path=str(link))

            self.assertFalse(result.ok)
            self.assertTrue(link.exists())

    def test_find_large_items_reports_biggest_children(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            small = root / "small.txt"
            large_dir = root / "large"
            large_dir.mkdir()
            small.write_bytes(b"x" * 10)
            (large_dir / "data.bin").write_bytes(b"x" * 100)

            tools = {tool.name: tool for tool in make_file_tools(_settings(root))}
            result = tools["find_large_items"].handler(root=str(root), limit=2)

            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.output["items"][0]["name"], "large")
            self.assertEqual(result.output["items"][0]["size_bytes"], 100)


class RegistryTests(unittest.TestCase):
    def test_registry_exposes_current_safe_macos_tools_without_git(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            registry = build_registry(_settings(root), memory=MemoryStore(root / "memory.json"))
            names = {schema["name"] for schema in registry.schemas()}

            self.assertIn("get_battery_info", names)
            self.assertIn("get_volume", names)
            self.assertIn("activate_camera_face_detection", names)
            self.assertIn("analyze_directory", names)
            self.assertIn("move_to_trash", names)
            self.assertIn("remember_fact", names)
            self.assertNotIn("git_status", names)
            self.assertNotIn("github_list_repositories", names)

    def test_registry_returns_safety_errors_without_internal_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = build_registry(_settings(Path(tmp).resolve()))

            result = registry.execute("open_safe_url", {"url": "file:///etc/passwd"})

            self.assertFalse(result.ok)
            self.assertEqual(result.error, "Solo se permiten URLs http o https.")


class VisionToolTests(unittest.TestCase):
    def test_camera_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tools = {tool.name: tool for tool in make_vision_tools(_settings(root))}

            result = tools["activate_camera_face_detection"].handler(confirm=False)

            self.assertFalse(result.ok)
            self.assertEqual(result.output["needs_confirmation"], True)

    def test_missing_cascade_classifier_is_reported_cleanly(self) -> None:
        class MinimalCv2:
            pass

        classifier, warning = _load_face_classifier(MinimalCv2())

        self.assertIsNone(classifier)
        self.assertEqual(warning, "Esta instalación de OpenCV no incluye un detector facial compatible.")

    def test_installed_opencv_loads_face_detector(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV no está instalado.")

        detector, warning = _load_face_classifier(cv2)

        self.assertIsNotNone(detector, warning)
        self.assertIn(detector.backend, {"haar", "yunet", "apple_vision", "apple_vision_ane"})

    def test_apple_vision_detector_initialization(self) -> None:
        from macbrain.vision import AppleVisionDetector
        detector = AppleVisionDetector()
        self.assertIn(detector.backend, {"apple_vision_ane", "fallback_opencv", "unsupported_platform"})

    def test_frame_brightness_detects_black_frame(self) -> None:
        try:
            import cv2
            import numpy
        except ImportError:
            self.skipTest("OpenCV o NumPy no están instalados.")

        frame = numpy.zeros((10, 10, 3), dtype=numpy.uint8)

        self.assertEqual(_frame_brightness(cv2, frame), 0.0)

    def test_close_camera_window_destroys_and_pumps_events(self) -> None:
        class FakeCv2:
            def __init__(self) -> None:
                self.destroyed_window = None
                self.destroyed_all = False
                self.wait_key_calls = 0

            def destroyWindow(self, name: str) -> None:
                self.destroyed_window = name

            def destroyAllWindows(self) -> None:
                self.destroyed_all = True

            def waitKey(self, _delay: int) -> int:
                self.wait_key_calls += 1
                return -1

        fake = FakeCv2()

        self.assertTrue(_close_camera_window(fake))
        self.assertEqual(fake.destroyed_window, WINDOW_NAME)
        self.assertTrue(fake.destroyed_all)
        self.assertEqual(fake.wait_key_calls, 20)


if __name__ == "__main__":
    unittest.main()
