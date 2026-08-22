from __future__ import annotations

from macbrain.models import Tool, ToolResult, ToolRisk
from macbrain.sessions import SessionContext


VALID_STATUSES = {"pending", "in_progress", "completed"}


def make_agent_state_tools(context: SessionContext) -> list[Tool]:
    def update_plan(items: list[dict[str, str]], explanation: str | None = None) -> ToolResult:
        if len(items) > 20:
            return ToolResult(False, None, "El plan no puede superar 20 pasos.")
        cleaned: list[dict[str, str]] = []
        active = 0
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                return ToolResult(False, None, f"El paso {index} no es un objeto.")
            step = " ".join(str(item.get("step", "")).split())[:240]
            status = str(item.get("status", "pending"))
            if not step or status not in VALID_STATUSES:
                return ToolResult(False, None, f"El paso {index} es inválido.")
            if status == "in_progress":
                active += 1
            cleaned.append({"step": step, "status": status})
        if active > 1:
            return ToolResult(False, None, "Solo un paso puede estar en progreso.")
        context.store.set_plan(context.session_id, cleaned)
        return ToolResult(True, {
            "items": cleaned,
            "explanation": (explanation or "").strip()[:500],
        })

    def get_plan() -> ToolResult:
        items = context.store.get_plan(context.session_id)
        return ToolResult(True, {"items": items, "count": len(items)})

    def rename_session(title: str) -> ToolResult:
        try:
            clean_title = context.store.set_title(context.session_id, title)
        except ValueError as exc:
            return ToolResult(False, None, str(exc))
        return ToolResult(True, {"title": clean_title, "session_id": context.session_id})

    return [
        Tool(
            name="update_plan",
            description=(
                "Crea o actualiza el plan visible de una tarea compleja. "
                "Úsalo cuando haya al menos tres pasos verificables y actualiza estados al avanzar."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "step": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": sorted(VALID_STATUSES),
                                },
                            },
                            "required": ["step", "status"],
                        },
                    },
                    "explanation": {"type": ["string", "null"]},
                },
                "required": ["items"],
            },
            handler=update_plan,
            category="agent",
            risk=ToolRisk.SENSITIVE,
        ),
        Tool(
            name="get_plan",
            description="Consulta el plan actual de la sesión.",
            parameters={"type": "object", "properties": {}},
            handler=get_plan,
            category="agent",
        ),
        Tool(
            name="rename_session",
            description=(
                "Cambia el título visible de la sesión actual. "
                "Úsalo cuando el usuario pida renombrar, titular o cambiar el nombre de esta conversación."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Nuevo título breve para la sesión actual.",
                    },
                },
                "required": ["title"],
            },
            handler=rename_session,
            category="agent",
            risk=ToolRisk.SENSITIVE,
        ),
    ]
