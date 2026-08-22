from __future__ import annotations

from macbrain.models import Tool, ToolResult
from macbrain.skills import SkillStore


def make_skill_tools(skills: SkillStore) -> list[Tool]:
    def list_skills() -> ToolResult:
        items = [
            {"name": item.name, "description": item.description}
            for item in skills.list()
        ]
        return ToolResult(True, {"skills": items, "count": len(items)})

    def read_skill(name: str) -> ToolResult:
        try:
            content = skills.read(name)
        except ValueError as exc:
            return ToolResult(False, None, str(exc))
        return ToolResult(True, {"name": name, "instructions": content})

    return [
        Tool(
            name="list_skills",
            description="Lista skills locales reutilizables disponibles para tareas especializadas.",
            parameters={"type": "object", "properties": {}},
            handler=list_skills,
            category="agent",
        ),
        Tool(
            name="read_skill",
            description="Lee las instrucciones completas de una skill local antes de usarla.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=read_skill,
            category="agent",
        ),
    ]
