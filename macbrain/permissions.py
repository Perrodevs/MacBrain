from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import Any

from macbrain.config import Settings
from macbrain.models import ConfirmationMode, Tool, ToolRisk


class PermissionDecision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class PermissionCheck:
    decision: PermissionDecision
    reason: str


class PermissionManager:
    """Applies deterministic policy before a tool handler can run."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.state_dir / "permissions.json"
        self._overrides = self._load_overrides()

    def _load_overrides(self) -> dict[str, PermissionDecision]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        raw = payload.get("tools", {}) if isinstance(payload, dict) else {}
        if not isinstance(raw, dict):
            return {}
        overrides: dict[str, PermissionDecision] = {}
        for name, decision in raw.items():
            try:
                overrides[str(name)] = PermissionDecision(str(decision))
            except ValueError:
                continue
        return overrides

    def set_override(self, tool_name: str, decision: str | None) -> None:
        name = tool_name.strip()
        if not name:
            raise ValueError("Indica una herramienta.")
        if decision is None or decision == "default":
            self._overrides.pop(name, None)
        else:
            self._overrides[name] = PermissionDecision(decision)
        self._save_overrides()

    def set_all_overrides(self, tools: list[Tool], decision: str) -> int:
        permission = PermissionDecision(decision)
        for tool in tools:
            self._overrides[tool.name] = permission
        self._save_overrides()
        return len(tools)

    def clear_overrides(self) -> None:
        self._overrides.clear()
        self._save_overrides()

    def _save_overrides(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tools": {
                key: value.value for key, value in sorted(self._overrides.items())
            }
        }
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(self.path)

    def check(self, tool: Tool, arguments: dict[str, Any]) -> PermissionCheck:
        # Argument-level security check: Dynamic/opaque/risky commands always require explicit interactive confirmation
        if tool.name == "run_workspace_command":
            cmd = arguments.get("command", [])
            if isinstance(cmd, list) and cmd:
                from macbrain.tools.code import is_risky_build_command
                is_risky, reason = is_risky_build_command(cmd)
                if is_risky:
                    return PermissionCheck(
                        PermissionDecision.ASK,
                        f"Comando dinámico u opaco detectado ({reason}). Requiere confirmación interactiva obligatoria.",
                    )

        override = self._overrides.get(tool.name)
        if override is not None:
            return PermissionCheck(override, "Regla personalizada de la herramienta.")

        if tool.confirmation == ConfirmationMode.ALWAYS:
            return PermissionCheck(
                PermissionDecision.ASK,
                "Esta acción siempre necesita confirmación explícita.",
            )

        if tool.risk == ToolRisk.EXECUTE:
            return PermissionCheck(
                PermissionDecision.ASK,
                "La ejecución de comandos necesita confirmación explícita.",
            )

        if tool.risk == ToolRisk.WRITE:
            if self.settings.permission_mode == "safe" or self.settings.confirm_writes:
                return PermissionCheck(
                    PermissionDecision.ASK,
                    "Las escrituras están configuradas para pedir confirmación.",
                )
            return PermissionCheck(
                PermissionDecision.ALLOW,
                "Escritura permitida por el modo avanzado.",
            )

        return PermissionCheck(PermissionDecision.ALLOW, "Acción de solo lectura.")

    def rows(self, tools: list[Tool]) -> list[tuple[str, str, str, str]]:
        rows: list[tuple[str, str, str, str]] = []
        for tool in sorted(tools, key=lambda item: (item.category, item.name)):
            check = self.check(tool, {})
            rows.append(
                (tool.name, tool.category, tool.risk.value, check.decision.value)
            )
        return rows
