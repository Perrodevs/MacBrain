from __future__ import annotations

import ctypes
import ctypes.util
import platform

from macbrain.config import Settings
from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk
from macbrain.safety import validate_volume


def _fourcc(value: str) -> int:
    return int.from_bytes(value.encode("ascii"), "big")


class AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


K_AUDIO_OBJECT_SYSTEM_OBJECT = 1
K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL = _fourcc("glob")
K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT = _fourcc("outp")
K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER = 0
K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE = _fourcc("dOut")
K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR = _fourcc("volm")
K_AUDIO_DEVICE_PROPERTY_MUTE = _fourcc("mute")
K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MASTER_VOLUME = _fourcc("vmvc")


def _requires_macos() -> ToolResult | None:
    if platform.system() != "Darwin":
        return ToolResult(False, None, "Esta herramienta requiere macOS.")
    return None


def _core_audio() -> ctypes.CDLL:
    path = ctypes.util.find_library("CoreAudio")
    if not path:
        raise RuntimeError("No se encontró CoreAudio.")
    core_audio = ctypes.CDLL(path)
    core_audio.AudioObjectGetPropertyData.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    core_audio.AudioObjectGetPropertyData.restype = ctypes.c_int32
    core_audio.AudioObjectSetPropertyData.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    core_audio.AudioObjectSetPropertyData.restype = ctypes.c_int32
    if hasattr(core_audio, "AudioHardwareServiceGetPropertyData"):
        core_audio.AudioHardwareServiceGetPropertyData.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(AudioObjectPropertyAddress),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        core_audio.AudioHardwareServiceGetPropertyData.restype = ctypes.c_int32
    if hasattr(core_audio, "AudioHardwareServiceSetPropertyData"):
        core_audio.AudioHardwareServiceSetPropertyData.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(AudioObjectPropertyAddress),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        core_audio.AudioHardwareServiceSetPropertyData.restype = ctypes.c_int32
    return core_audio


def _address(selector: int, scope: int, element: int) -> AudioObjectPropertyAddress:
    return AudioObjectPropertyAddress(selector, scope, element)


def _status_error(action: str, status: int) -> RuntimeError:
    return RuntimeError(f"CoreAudio falló al {action}. Código: {status}")


def _default_output_device(core_audio: ctypes.CDLL) -> int:
    device = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(device))
    address = _address(
        K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
        K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER,
    )
    status = core_audio.AudioObjectGetPropertyData(
        K_AUDIO_OBJECT_SYSTEM_OBJECT,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(device),
    )
    if status != 0:
        raise _status_error("obtener el dispositivo de salida", status)
    if device.value == 0:
        raise RuntimeError("macOS no reportó un dispositivo de salida de audio activo.")
    return int(device.value)


def _get_float_property(core_audio: ctypes.CDLL, device: int, selector: int, element: int) -> float:
    value = ctypes.c_float(0)
    size = ctypes.c_uint32(ctypes.sizeof(value))
    address = _address(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, element)
    status = core_audio.AudioObjectGetPropertyData(
        device,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(value),
    )
    if status != 0:
        raise _status_error("leer una propiedad de audio", status)
    return float(value.value)


def _get_service_float_property(
    core_audio: ctypes.CDLL,
    device: int,
    selector: int,
    element: int,
) -> float:
    value = ctypes.c_float(0)
    size = ctypes.c_uint32(ctypes.sizeof(value))
    address = _address(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, element)
    status = core_audio.AudioHardwareServiceGetPropertyData(
        device,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(value),
    )
    if status != 0:
        raise _status_error("leer volumen virtual", status)
    return float(value.value)


def _set_float_property(
    core_audio: ctypes.CDLL,
    device: int,
    selector: int,
    element: int,
    value: float,
) -> None:
    c_value = ctypes.c_float(value)
    size = ctypes.c_uint32(ctypes.sizeof(c_value))
    address = _address(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, element)
    status = core_audio.AudioObjectSetPropertyData(
        device,
        ctypes.byref(address),
        0,
        None,
        size,
        ctypes.byref(c_value),
    )
    if status != 0:
        raise _status_error("cambiar una propiedad de audio", status)


def _set_service_float_property(
    core_audio: ctypes.CDLL,
    device: int,
    selector: int,
    element: int,
    value: float,
) -> None:
    c_value = ctypes.c_float(value)
    size = ctypes.c_uint32(ctypes.sizeof(c_value))
    address = _address(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, element)
    status = core_audio.AudioHardwareServiceSetPropertyData(
        device,
        ctypes.byref(address),
        0,
        None,
        size,
        ctypes.byref(c_value),
    )
    if status != 0:
        raise _status_error("cambiar volumen virtual", status)


def _get_int_property(core_audio: ctypes.CDLL, device: int, selector: int, element: int) -> int:
    value = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(value))
    address = _address(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, element)
    status = core_audio.AudioObjectGetPropertyData(
        device,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(value),
    )
    if status != 0:
        raise _status_error("leer una propiedad de audio", status)
    return int(value.value)


def _set_int_property(
    core_audio: ctypes.CDLL,
    device: int,
    selector: int,
    element: int,
    value: int,
) -> None:
    c_value = ctypes.c_uint32(value)
    size = ctypes.c_uint32(ctypes.sizeof(c_value))
    address = _address(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, element)
    status = core_audio.AudioObjectSetPropertyData(
        device,
        ctypes.byref(address),
        0,
        None,
        size,
        ctypes.byref(c_value),
    )
    if status != 0:
        raise _status_error("cambiar una propiedad de audio", status)


def _read_volume(core_audio: ctypes.CDLL, device: int) -> float:
    if hasattr(core_audio, "AudioHardwareServiceGetPropertyData"):
        try:
            return _get_service_float_property(
                core_audio,
                device,
                K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MASTER_VOLUME,
                K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER,
            )
        except RuntimeError:
            pass

    try:
        return _get_float_property(
            core_audio,
            device,
            K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
            K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER,
        )
    except RuntimeError:
        channels = [
            _get_float_property(core_audio, device, K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR, element)
            for element in (1, 2)
        ]
        return sum(channels) / len(channels)


def _write_volume(core_audio: ctypes.CDLL, device: int, volume: float) -> None:
    if hasattr(core_audio, "AudioHardwareServiceSetPropertyData"):
        try:
            _set_service_float_property(
                core_audio,
                device,
                K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MASTER_VOLUME,
                K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER,
                volume,
            )
            return
        except RuntimeError:
            pass

    try:
        _set_float_property(
            core_audio,
            device,
            K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
            K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER,
            volume,
        )
        return
    except RuntimeError:
        pass

    for element in (1, 2):
        _set_float_property(core_audio, device, K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR, element, volume)


def _read_mute(core_audio: ctypes.CDLL, device: int) -> bool | None:
    for element in (K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER, 1, 2):
        try:
            return bool(_get_int_property(core_audio, device, K_AUDIO_DEVICE_PROPERTY_MUTE, element))
        except RuntimeError:
            continue
    return None


def _write_mute(core_audio: ctypes.CDLL, device: int, muted: bool) -> None:
    value = 1 if muted else 0
    try:
        _set_int_property(
            core_audio,
            device,
            K_AUDIO_DEVICE_PROPERTY_MUTE,
            K_AUDIO_OBJECT_PROPERTY_ELEMENT_MASTER,
            value,
        )
        return
    except RuntimeError:
        pass

    for element in (1, 2):
        _set_int_property(core_audio, device, K_AUDIO_DEVICE_PROPERTY_MUTE, element, value)


def make_audio_tools(_settings: Settings) -> list[Tool]:
    def get_volume() -> ToolResult:
        macos_error = _requires_macos()
        if macos_error:
            return macos_error

        try:
            core_audio = _core_audio()
            device = _default_output_device(core_audio)
            volume = round(_read_volume(core_audio, device) * 100)
            muted = _read_mute(core_audio, device)
        except RuntimeError as exc:
            return ToolResult(False, None, str(exc))
        return ToolResult(True, {"volume": volume, "muted": muted, "device_id": device})

    def set_volume(volume: int) -> ToolResult:
        macos_error = _requires_macos()
        if macos_error:
            return macos_error

        safe_volume = validate_volume(volume)
        try:
            core_audio = _core_audio()
            device = _default_output_device(core_audio)
            _write_volume(core_audio, device, safe_volume / 100)
        except RuntimeError as exc:
            return ToolResult(False, None, str(exc))
        return ToolResult(True, {"volume": safe_volume, "device_id": device})

    def set_mute(muted: bool) -> ToolResult:
        macos_error = _requires_macos()
        if macos_error:
            return macos_error

        try:
            core_audio = _core_audio()
            device = _default_output_device(core_audio)
            _write_mute(core_audio, device, bool(muted))
        except RuntimeError as exc:
            return ToolResult(False, None, str(exc))
        return ToolResult(True, {"muted": bool(muted), "device_id": device})

    return [
        Tool(
            name="get_volume",
            description="Obtiene el volumen actual y si el audio está silenciado.",
            parameters={"type": "object", "properties": {}},
            handler=get_volume,
            category="audio",
        ),
        Tool(
            name="set_volume",
            description="Cambia el volumen del sistema con un valor validado entre 0 y 100.",
            parameters={
                "type": "object",
                "properties": {
                    "volume": {"type": "integer", "minimum": 0, "maximum": 100}
                },
                "required": ["volume"],
            },
            handler=set_volume,
            category="audio",
            risk=ToolRisk.SENSITIVE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
        Tool(
            name="set_mute",
            description="Silencia o restaura el audio del sistema.",
            parameters={
                "type": "object",
                "properties": {"muted": {"type": "boolean"}},
                "required": ["muted"],
            },
            handler=set_mute,
            category="audio",
            risk=ToolRisk.SENSITIVE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
    ]
