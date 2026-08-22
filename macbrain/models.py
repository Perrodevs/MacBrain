from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from copy import deepcopy
from typing import Any, Callable


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: Any
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
        }


class ToolRisk(str, Enum):
    """Risk class used by the runtime, never by the language model."""

    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    SENSITIVE = "sensitive"


class ConfirmationMode(str, Enum):
    NEVER = "never"
    WHEN_CONFIGURED = "when_configured"
    ALWAYS = "always"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., ToolResult]
    examples: list[str] = field(default_factory=list)
    category: str = "general"
    risk: ToolRisk = ToolRisk.READ
    confirmation: ConfirmationMode = ConfirmationMode.NEVER

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "examples": self.examples,
        }

    def openai_schema(self) -> dict[str, Any]:
        parameters = deepcopy(self.parameters)
        properties = parameters.get("properties", {})
        properties.pop("confirm", None)
        if "required" in parameters:
            parameters["required"] = [
                item for item in parameters["required"] if item != "confirm"
            ]
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }
