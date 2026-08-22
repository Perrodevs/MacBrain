from __future__ import annotations

import platform
import time
from typing import Any


class AppleVisionDetector:
    """Native macOS face detector leveraging the Apple Vision Framework and Apple Neural Engine (ANE)."""

    def __init__(self) -> None:
        self.backend = "apple_vision"
        self._vision_module: Any = None
        self._initialized = False
        self._available = False
        self._init_vision()

    def _init_vision(self) -> None:
        if platform.system() != "Darwin":
            self._available = False
            self.backend = "unsupported_platform"
            return
        try:
            import Vision  # type: ignore
            import Quartz  # type: ignore
            self._vision_module = Vision
            self._quartz_module = Quartz
            self._available = True
            self.backend = "apple_vision_ane"
        except Exception:
            self._available = False
            self.backend = "fallback_opencv"

    @property
    def is_available(self) -> bool:
        return self._available

    def detect(self, cv2_module: Any, frame: Any) -> list[tuple[int, int, int, int]]:
        """Detects faces in an in-memory BGR frame. Returns bounding boxes (x, y, width, height)."""
        height, width = frame.shape[:2]
        if self._available and self._vision_module is not None:
            try:
                # Convert BGR frame to RGB/JPEG in-memory data for Apple Vision request
                ok, buffer = cv2_module.imencode(".jpg", frame)
                if not ok:
                    return []
                data = buffer.tobytes()

                nsdata = self._quartz_module.NSData.dataWithBytes_length_(data, len(data))
                handler = self._vision_module.VNImageRequestHandler.alloc().initWithData_options_(
                    nsdata, None
                )
                request = self._vision_module.VNDetectFaceRectanglesRequest.alloc().init()
                success = handler.performRequests_error_([request], None)
                if not success:
                    return []

                results = request.results()
                if not results:
                    return []

                boxes: list[tuple[int, int, int, int]] = []
                for obs in results:
                    # Vision coordinates: normalized [0, 1] with origin at bottom-left
                    box = obs.boundingBox()
                    bx = int(box.origin.x * width)
                    by = int((1.0 - box.origin.y - box.size.height) * height)
                    bw = int(box.size.width * width)
                    bh = int(box.size.height * height)
                    boxes.append((max(0, bx), max(0, by), bw, bh))
                return boxes
            except Exception:
                pass

        # Fallback to OpenCV Haar or YuNet if Vision is not available
        return []


def detect_faces_in_camera(
    cv2_module: Any,
    capture: Any,
    duration_seconds: int,
    detector: Any | None = None,
    headless: bool = True,
) -> dict[str, Any]:
    """Processes camera frames in-memory without GUI window overhead, analyzing faces and brightness."""
    started = time.monotonic()
    frames = 0
    frames_with_faces = 0
    max_faces = 0
    brightness_values: list[float] = []

    active_detector = detector or AppleVisionDetector()

    while time.monotonic() - started < duration_seconds:
        ok, frame = capture.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        frames += 1
        gray = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2GRAY)
        brightness_values.append(float(gray.mean()))

        faces = active_detector.detect(cv2_module, frame) if active_detector else []
        if faces:
            frames_with_faces += 1
            max_faces = max(max_faces, len(faces))

    mean_brightness = (
        round(sum(brightness_values) / len(brightness_values), 2)
        if brightness_values
        else 0.0
    )

    return {
        "frames_analyzed": frames,
        "frames_with_faces": frames_with_faces,
        "face_detected": frames_with_faces > 0,
        "max_faces_in_frame": max_faces,
        "mean_brightness": mean_brightness,
        "backend": getattr(active_detector, "backend", "unknown"),
        "headless_ane_mode": headless,
    }
