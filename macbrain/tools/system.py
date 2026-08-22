from __future__ import annotations

import platform
import shutil
import os

from macbrain.config import Settings
from macbrain.models import Tool, ToolResult
from macbrain.safety import resolve_allowed_path
from macbrain.subprocess_utils import run_command


def _requires_macos() -> ToolResult | None:
    if platform.system() != "Darwin":
        return ToolResult(False, None, "Esta herramienta requiere macOS.")
    return None


def _parse_int(raw: str) -> int | None:
    try:
        return int(raw.strip().rstrip("."))
    except ValueError:
        return None


def _format_bytes(value: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{value} B"


def make_system_tools(settings: Settings) -> list[Tool]:
    def get_battery_info() -> ToolResult:
        macos_error = _requires_macos()
        if macos_error:
            return macos_error

        result = run_command(
            ["pmset", "-g", "batt"],
            timeout=8,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo consultar batería.")

        output = result.stdout
        percent: int | None = None
        charging: bool | None = None
        power_source: str | None = None

        lines = output.splitlines()
        if lines:
            power_source = lines[0].replace("Now drawing from ", "").strip("'")
        for line in lines:
            if "%" in line:
                before_percent = line.split("%", 1)[0].rsplit(None, 1)[-1]
                percent = _parse_int(before_percent)
                charging = "charging" in line.lower() and "discharging" not in line.lower()
                break

        return ToolResult(
            True,
            {
                "percent": percent,
                "charging": charging,
                "power_source": power_source,
                "raw": output,
            },
        )

    def get_memory_info() -> ToolResult:
        macos_error = _requires_macos()
        if macos_error:
            return macos_error

        vm_result = run_command(
            ["vm_stat"],
            timeout=8,
            max_output_chars=settings.max_output_chars,
        )
        if vm_result.returncode != 0:
            return ToolResult(False, None, vm_result.stderr or "No se pudo consultar memoria.")

        page_size = os.sysconf("SC_PAGE_SIZE")
        pages: dict[str, int] = {}
        for line in vm_result.stdout.splitlines():
            if ":" not in line:
                continue
            key, raw_value = line.split(":", 1)
            value = _parse_int(raw_value.strip())
            if value is not None:
                pages[key.strip()] = value

        free_pages = pages.get("Pages free", 0)
        inactive_pages = pages.get("Pages inactive", 0)
        speculative_pages = pages.get("Pages speculative", 0)
        active_pages = pages.get("Pages active", 0)
        wired_pages = pages.get("Pages wired down", 0)
        compressed_pages = pages.get("Pages occupied by compressor", 0)

        available = (free_pages + inactive_pages + speculative_pages) * page_size
        used = (active_pages + wired_pages + compressed_pages) * page_size
        try:
            total = os.sysconf("SC_PHYS_PAGES") * page_size
        except (OSError, ValueError):
            total = None

        return ToolResult(
            True,
            {
                "total_bytes": total,
                "total_human": _format_bytes(total) if total is not None else None,
                "used_estimated_bytes": used,
                "used_estimated_human": _format_bytes(used),
                "available_estimated_bytes": available,
                "available_estimated_human": _format_bytes(available),
                "page_size": page_size,
            },
        )

    def get_storage_info(path: str | None = None) -> ToolResult:
        if path:
            target_path = resolve_allowed_path(path, settings.allowed_roots)
        else:
            existing_roots = [root for root in settings.allowed_roots if root.exists()]
            if not existing_roots:
                return ToolResult(False, None, "No hay raíces permitidas existentes para consultar.")
            target_path = existing_roots[0]
        target = str(target_path)
        usage = shutil.disk_usage(target)
        return ToolResult(
            True,
            {
                "path": target,
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "total_human": _format_bytes(usage.total),
                "used_human": _format_bytes(usage.used),
                "free_human": _format_bytes(usage.free),
            },
        )

    def get_system_info() -> ToolResult:
        return ToolResult(
            True,
            {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "python_version": platform.python_version(),
            },
        )

    def list_processes(limit: int = 40) -> ToolResult:
        macos_error = _requires_macos()
        if macos_error:
            return macos_error

        safe_limit = max(1, min(int(limit), 200))
        result = run_command(
            ["ps", "-axo", "pid,comm,%cpu,%mem", "-r"],
            timeout=8,
            max_output_chars=settings.max_output_chars,
        )
        if result.returncode != 0:
            return ToolResult(False, None, result.stderr or "No se pudo listar procesos.")

        processes: list[dict[str, object]] = []
        for line in result.stdout.splitlines()[1 : safe_limit + 1]:
            parts = line.split(None, 3)
            if len(parts) != 4:
                continue
            pid, command, cpu, memory = parts
            processes.append(
                {
                    "pid": int(pid),
                    "command": command,
                    "cpu_percent": float(cpu),
                    "memory_percent": float(memory),
                }
            )

        return ToolResult(True, {"processes": processes, "count": len(processes)})

    return [
        Tool(
            name="get_battery_info",
            description="Consulta el estado actual de batería de macOS.",
            parameters={"type": "object", "properties": {}},
            handler=get_battery_info,
        ),
        Tool(
            name="get_memory_info",
            description="Consulta memoria RAM total, usada y disponible estimada.",
            parameters={"type": "object", "properties": {}},
            handler=get_memory_info,
        ),
        Tool(
            name="get_storage_info",
            description="Consulta almacenamiento disponible para una ruta permitida o raíz principal.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": ["string", "null"]}},
            },
            handler=get_storage_info,
        ),
        Tool(
            name="get_system_info",
            description="Consulta información básica del sistema y Python.",
            parameters={"type": "object", "properties": {}},
            handler=get_system_info,
        ),
        Tool(
            name="list_processes",
            description="Lista procesos activos para inspección, sin terminarlos.",
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 200}},
            },
            handler=list_processes,
        ),
    ]
