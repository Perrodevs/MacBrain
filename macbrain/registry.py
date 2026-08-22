from __future__ import annotations

from typing import Any

from macbrain.cancellation import (
    CancellationToken,
    OperationCancelled,
    bind_cancellation_token,
    reset_cancellation_token,
)
from macbrain.config import Settings
from macbrain.memory import MemoryStore
from macbrain.models import Tool, ToolResult
from macbrain.permissions import PermissionDecision, PermissionManager
from macbrain.safety import SafetyError
from macbrain.tools.audio import make_audio_tools
from macbrain.tools.agent_state import make_agent_state_tools
from macbrain.tools.code import make_code_tools
from macbrain.tools.files import make_file_tools
from macbrain.tools.index import make_index_tools
from macbrain.tools.macos import make_macos_tools
from macbrain.tools.memory import make_memory_tools
from macbrain.tools.system import make_system_tools
from macbrain.tools.skills import make_skill_tools
from macbrain.tools.vision import make_vision_tools
from macbrain.workspace import CheckpointStore
from macbrain.sessions import SessionContext
from macbrain.indexing import WorkspaceIndex
from macbrain.mcp import load_mcp_tools
from macbrain.skills import SkillStore


class ToolRegistry:
    def __init__(
        self,
        tools: list[Tool],
        permission_manager: PermissionManager | None = None,
    ) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self.permissions = permission_manager

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def openai_schemas(self, profile: str = "auto") -> list[dict[str, Any]]:
        tools = self._tools.values()
        if profile == "assistant":
            tools = [tool for tool in tools if tool.category != "code"]
        return [tool.openai_schema() for tool in tools]

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_confirmed: bool = False,
        cancellation_token: CancellationToken | None = None,
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, None, f"Herramienta desconocida: {name}")

        if not isinstance(arguments, dict):
            return ToolResult(False, None, "Los argumentos deben ser un objeto JSON.")

        clean_arguments = dict(arguments)
        # Confirmation is runtime-owned. A model can never approve its own action.
        if "confirm" in tool.parameters.get("properties", {}):
            clean_arguments["confirm"] = bool(user_confirmed)

        validation_error = _validate_arguments(tool.parameters, clean_arguments)
        if validation_error:
            return ToolResult(False, None, validation_error)

        if self.permissions is not None and not user_confirmed:
            permission = self.permissions.check(tool, clean_arguments)
            if permission.decision == PermissionDecision.DENY:
                return ToolResult(
                    False,
                    {"permission": "deny", "tool": name},
                    f"Permiso denegado para {name}. {permission.reason}",
                )
            if permission.decision == PermissionDecision.ASK:
                return ToolResult(
                    False,
                    {
                        "needs_confirmation": True,
                        "permission": "ask",
                        "tool": name,
                        "arguments": clean_arguments,
                    },
                    _confirmation_message(tool, clean_arguments),
                )
            if permission.decision == PermissionDecision.ALLOW and "confirm" in tool.parameters.get("properties", {}):
                clean_arguments["confirm"] = True

        binding = bind_cancellation_token(cancellation_token)
        try:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            result = tool.handler(**clean_arguments)
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return result
        except OperationCancelled as exc:
            return ToolResult(False, {"cancelled": True}, str(exc))
        except SafetyError as exc:
            return ToolResult(False, None, str(exc))
        except TypeError as exc:
            return ToolResult(False, None, f"Argumentos inválidos: {exc}")
        except Exception as exc:
            return ToolResult(False, None, f"Error interno de herramienta: {exc}")
        finally:
            reset_cancellation_token(binding)


def _confirmation_message(tool: Tool, arguments: dict[str, Any]) -> str:
    if tool.name == "apply_text_edits":
        return (
            f"¿Permites aplicar {len(arguments.get('edits', []))} edición(es) "
            f"a {arguments.get('path', 'este archivo')}? Responde sí o no."
        )
    if tool.name == "create_text_file":
        return (
            f"¿Permites escribir {arguments.get('path', 'este archivo')} "
            f"({len(str(arguments.get('content', '')))} caracteres)? Responde sí o no."
        )
    if tool.name == "run_workspace_command":
        command = " ".join(str(item) for item in arguments.get("command", []))
        return f"¿Permites ejecutar `{command}` en {arguments.get('cwd', '')}? Responde sí o no."
    visible = ", ".join(
        f"{key}={value!r}" for key, value in arguments.items() if key != "confirm"
    )
    detail = f" ({visible})" if visible else ""
    return f"¿Permites ejecutar {tool.name}{detail}? Responde sí o no."


def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for name in required:
        if name not in arguments:
            return f"Falta el argumento requerido: {name}."

    for name, value in arguments.items():
        definition = properties.get(name)
        if definition is None:
            return f"Argumento desconocido para la herramienta: {name}."
        error = _validate_value(name, value, definition)
        if error:
            return error
    return None


def _validate_value(name: str, value: Any, definition: dict[str, Any]) -> str | None:
    expected = definition.get("type")
    allowed_types = expected if isinstance(expected, list) else [expected]
    if expected and not any(_matches_json_type(value, item) for item in allowed_types):
        readable = ", ".join(str(item) for item in allowed_types)
        return f"El argumento {name} debe ser de tipo {readable}."
    if "enum" in definition and value not in definition["enum"]:
        return f"El argumento {name} no está entre los valores permitidos."
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in definition and value < definition["minimum"]:
            return f"El argumento {name} es menor que el mínimo permitido."
        if "maximum" in definition and value > definition["maximum"]:
            return f"El argumento {name} supera el máximo permitido."
    if isinstance(value, list) and isinstance(definition.get("items"), dict):
        for index, item in enumerate(value):
            error = _validate_value(f"{name}[{index}]", item, definition["items"])
            if error:
                return error
    if isinstance(value, dict):
        nested_properties = definition.get("properties", {})
        for required in definition.get("required", []):
            if required not in value:
                return f"Falta el campo requerido {name}.{required}."
        for nested_name, nested_value in value.items():
            nested_definition = nested_properties.get(nested_name)
            if nested_definition is None:
                return f"Campo desconocido: {name}.{nested_name}."
            error = _validate_value(
                f"{name}.{nested_name}", nested_value, nested_definition
            )
            if error:
                return error
    return None


def _matches_json_type(value: Any, expected: str | None) -> bool:
    mapping = {
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "null": lambda item: item is None,
    }
    checker = mapping.get(str(expected))
    return checker(value) if checker is not None else True


def build_registry(
    settings: Settings,
    memory: MemoryStore | None = None,
    checkpoints: CheckpointStore | None = None,
    session_context: SessionContext | None = None,
) -> ToolRegistry:
    permissions = PermissionManager(settings)
    checkpoint_store = checkpoints or CheckpointStore(settings.state_dir / "state.db")
    workspace_index = WorkspaceIndex(settings.state_dir / "state.db")
    skill_store = SkillStore(settings.state_dir / "skills")
    tools: list[Tool] = []
    tools.extend(make_macos_tools(settings))
    tools.extend(make_file_tools(settings, checkpoints=checkpoint_store))
    tools.extend(make_code_tools(settings, checkpoint_store))
    tools.extend(make_index_tools(settings, workspace_index))
    tools.extend(make_skill_tools(skill_store))
    if memory is not None:
        tools.extend(make_memory_tools(memory))
    if session_context is not None:
        tools.extend(make_agent_state_tools(session_context))
    tools.extend(make_system_tools(settings))
    tools.extend(make_audio_tools(settings))
    tools.extend(make_vision_tools(settings))
    try:
        tools.extend(load_mcp_tools(settings.state_dir))
    except Exception:
        pass
    return ToolRegistry(tools, permission_manager=permissions)
