from __future__ import annotations

import platform
import multiprocessing
import queue
import time
from pathlib import Path
from typing import Any

from macbrain.config import Settings
from macbrain.cancellation import check_cancelled
from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
YUNET_MODEL = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"
MIN_USABLE_BRIGHTNESS = 3.0
CAMERA_WARMUP_SECONDS = 1.0
WINDOW_NAME = "MacBrain Eyes - Face Detection"


class FaceDetector:
    def __init__(self, backend: str, detector: Any) -> None:
        self.backend = backend
        self.detector = detector

    def detect(self, cv2: Any, frame: Any) -> list[tuple[int, int, int, int]]:
        if self.backend == "haar":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50),
            )
            return [(int(x), int(y), int(width), int(height)) for x, y, width, height in faces]

        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _ok, faces = self.detector.detect(frame)
        if faces is None:
            return []

        boxes: list[tuple[int, int, int, int]] = []
        for face in faces:
            x, y, box_width, box_height = face[:4]
            boxes.append((int(x), int(y), int(box_width), int(box_height)))
        return boxes


def _load_face_detector(cv2: Any) -> tuple[FaceDetector | Any | None, str | None]:
    # 1. Primary: Native Apple Vision Framework leveraging Apple Neural Engine (ANE)
    try:
        from macbrain.vision import AppleVisionDetector
        apple_vision = AppleVisionDetector()
        if apple_vision.is_available:
            return apple_vision, None
    except Exception:
        pass

    # 2. Secondary fallback: OpenCV Haar Cascade / YuNet
    classifier_type = getattr(cv2, "CascadeClassifier", None)
    if classifier_type is not None:
        data_module = getattr(cv2, "data", None)
        haarcascades = getattr(data_module, "haarcascades", "") if data_module else ""
        classifier_path = Path(haarcascades) / "haarcascade_frontalface_default.xml"
        if classifier_path.exists():
            classifier = classifier_type(str(classifier_path))
            if not classifier.empty():
                return FaceDetector("haar", classifier), None

    yunet_factory = getattr(cv2, "FaceDetectorYN_create", None)
    if yunet_factory is None:
        return None, "Esta instalación de OpenCV no incluye un detector facial compatible."
    if not YUNET_MODEL.exists():
        return None, f"No se encontró el modelo YuNet: {YUNET_MODEL}"

    detector = yunet_factory(
        str(YUNET_MODEL),
        "",
        (320, 320),
        0.7,
        0.3,
        5000,
    )
    return FaceDetector("yunet", detector), None


def _load_face_classifier(cv2: Any) -> tuple[FaceDetector | None, str | None]:
    return _load_face_detector(cv2)


def _frame_brightness(cv2: Any, frame: Any) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def _camera_candidates(cv2: Any, preferred_index: int) -> list[tuple[int, int]]:
    avfoundation = getattr(cv2, "CAP_AVFOUNDATION", None)
    candidates: list[tuple[int, int]] = []
    indexes = [preferred_index, *[index for index in range(5) if index != preferred_index]]
    if avfoundation is not None:
        candidates.extend((index, int(avfoundation)) for index in indexes)
    candidates.extend((index, int(getattr(cv2, "CAP_ANY", 0))) for index in indexes)
    return candidates


def _open_usable_camera(
    cv2: Any,
    preferred_index: int,
) -> tuple[Any | None, dict[str, object]]:
    attempts: list[dict[str, object]] = []
    best_capture = None
    best_brightness = -1.0
    best_attempt: dict[str, object] | None = None

    for index, backend in _camera_candidates(cv2, preferred_index):
        capture = cv2.VideoCapture(index, backend)
        if not capture.isOpened():
            attempts.append(
                {
                    "camera_index": index,
                    "backend": backend,
                    "opened": False,
                    "usable": False,
                }
            )
            capture.release()
            continue

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        started = time.monotonic()
        brightness_values: list[float] = []
        frames_read = 0
        while time.monotonic() - started < CAMERA_WARMUP_SECONDS:
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            frames_read += 1
            brightness_values.append(_frame_brightness(cv2, frame))

        mean_brightness = (
            sum(brightness_values) / len(brightness_values)
            if brightness_values
            else 0.0
        )
        usable = frames_read > 0 and mean_brightness >= MIN_USABLE_BRIGHTNESS
        attempt = {
            "camera_index": index,
            "backend": backend,
            "opened": True,
            "usable": usable,
            "frames_read": frames_read,
            "mean_brightness": round(mean_brightness, 2),
        }
        attempts.append(attempt)

        if usable:
            return capture, {
                "camera_index": index,
                "backend": backend,
                "attempts": attempts,
                "warmup_mean_brightness": round(mean_brightness, 2),
            }

        if mean_brightness > best_brightness:
            if best_capture is not None:
                best_capture.release()
            best_capture = capture
            best_brightness = mean_brightness
            best_attempt = attempt
        else:
            capture.release()

    if best_capture is not None:
        best_capture.release()

    return None, {
        "camera_index": best_attempt["camera_index"] if best_attempt else preferred_index,
        "backend": best_attempt["backend"] if best_attempt else None,
        "attempts": attempts,
        "warmup_mean_brightness": round(best_brightness, 2) if best_brightness >= 0 else 0.0,
    }


def _close_camera_window(cv2: Any, window_name: str = WINDOW_NAME) -> bool:
    closed = True
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        closed = False

    try:
        cv2.destroyAllWindows()
    except Exception:
        closed = False

    # HighGUI on macOS needs a few event-loop ticks after destroy calls.
    for _ in range(20):
        try:
            cv2.waitKey(1)
        except Exception:
            closed = False
            break

    return closed


def _window_was_closed(cv2: Any, window_name: str = WINDOW_NAME) -> bool:
    get_property = getattr(cv2, "getWindowProperty", None)
    if get_property is None:
        return False
    try:
        return get_property(window_name, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return True


def _run_camera_session(duration_seconds: int, camera_index: int, headless: bool = True) -> ToolResult:
    try:
        import cv2
    except ImportError:
        return ToolResult(
            False,
            None,
            "OpenCV no está instalado. Instala dependencias con: pip install -r requirements.txt",
        )

    face_detector, detector_warning = _load_face_detector(cv2)
    capture, camera_info = _open_usable_camera(cv2, camera_index)
    if capture is None:
        return ToolResult(
            False,
            camera_info,
            (
                "La cámara abrió pero macOS entregó frames negros o no entregó video útil. "
                "Revisa Ajustes del Sistema > Privacidad y seguridad > Cámara, permite Terminal, "
                "cierra otras apps que usen la cámara e intenta de nuevo."
            ),
        )

    frames = 0
    frames_with_faces = 0
    max_faces = 0
    brightness_values: list[float] = []
    window_closed = False
    cleanup_ok = True
    started = time.monotonic()
    try:
        if not headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        while time.monotonic() - started < duration_seconds:
            check_cancelled()
            if not headless and _window_was_closed(cv2):
                window_closed = True
                break
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            frames += 1
            brightness_values.append(_frame_brightness(cv2, frame))
            faces = face_detector.detect(cv2, frame) if face_detector is not None else []
            max_faces = max(max_faces, len(faces))
            if faces:
                frames_with_faces += 1
            if not headless:
                for x, y, width, height in faces:
                    cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    window_closed = True
                    break
    finally:
        capture.release()
        if not headless:
            cleanup_ok = _close_camera_window(cv2)

    return ToolResult(True, {
        "camera_index": camera_index,
        "selected_camera_index": camera_info["camera_index"],
        "camera_backend": camera_info["backend"],
        "duration_seconds": duration_seconds,
        "frames_analyzed": frames,
        "frames_with_faces": frames_with_faces,
        "face_detected": frames_with_faces > 0,
        "max_faces_in_frame": max_faces,
        "mean_brightness": round(sum(brightness_values) / len(brightness_values), 2) if brightness_values else 0.0,
        "window_closed_by_user": window_closed,
        "window_cleanup_requested": True,
        "window_cleanup_ok": cleanup_ok,
        "camera_attempts": camera_info["attempts"],
        "detector_available": face_detector is not None,
        "detector_backend": face_detector.backend if face_detector is not None else None,
        "detector_warning": detector_warning,
    })


def _camera_worker(result_queue: Any, duration_seconds: int, camera_index: int) -> None:
    try:
        result = _run_camera_session(duration_seconds, camera_index)
        result_queue.put(result.to_dict())
    except BaseException as exc:
        result_queue.put({"ok": False, "output": None, "error": f"El proceso de cámara falló: {exc}"})


def _run_isolated_camera(duration_seconds: int, camera_index: int) -> ToolResult:
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(
        target=_camera_worker,
        args=(result_queue, duration_seconds, camera_index),
        name="macbrain-camera",
    )
    process.start()
    deadline = time.monotonic() + duration_seconds + 15
    try:
        while process.is_alive() and time.monotonic() < deadline:
            check_cancelled()
            process.join(timeout=0.1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
            return ToolResult(False, None, "La cámara excedió el tiempo máximo y se cerró.")
        try:
            payload = result_queue.get(timeout=1)
        except queue.Empty:
            return ToolResult(False, {"exit_code": process.exitcode}, "El proceso de cámara terminó sin devolver un resultado.")
        return ToolResult(bool(payload.get("ok")), payload.get("output"), payload.get("error"))
    except BaseException:
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        raise
    finally:
        result_queue.close()


def make_vision_tools(_settings: Settings) -> list[Tool]:
    def activate_camera_face_detection(
        confirm: bool = False,
        duration_seconds: int = 15,
        camera_index: int = 0,
    ) -> ToolResult:
        if platform.system() != "Darwin":
            return ToolResult(False, None, "Esta herramienta requiere macOS.")

        if not confirm:
            return ToolResult(
                False,
                {"needs_confirmation": True, "camera_index": int(camera_index)},
                "Necesito confirmación explícita antes de activar la cámara.",
            )

        safe_duration = max(3, min(int(duration_seconds), 60))
        safe_camera = max(0, min(int(camera_index), 4))

        if _settings.isolate_vision:
            return _run_isolated_camera(safe_duration, safe_camera)
        return _run_camera_session(safe_duration, safe_camera)

    return [
        Tool(
            name="activate_camera_face_detection",
            description=(
                "Activa la cámara con OpenCV y detecta caras durante un tiempo limitado. "
                "Requiere confirmación explícita del usuario antes de usar la cámara."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "confirm": {
                        "type": "boolean",
                        "description": "Debe ser true solo si el usuario confirmó acceso a cámara.",
                    },
                    "duration_seconds": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 60,
                    },
                    "camera_index": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 4,
                    },
                },
            },
            handler=activate_camera_face_detection,
            examples=["Abre los ojos", "Activa la cámara y detecta mi cara"],
            category="vision",
            risk=ToolRisk.SENSITIVE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
    ]
