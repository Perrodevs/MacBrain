from __future__ import annotations

from macbrain.memory import MemoryStore
import re

from macbrain.models import ConfirmationMode, Tool, ToolResult, ToolRisk


SUBJECTS = {
    "human_user",
    "macbrain_agent",
    "project",
    "environment",
    "general",
}
LEGACY_KEYS = {
    "user_name": ("human_user", "name"),
    "user_relationship": ("human_user", "relationship"),
    "agent_name": ("macbrain_agent", "name"),
    "agent_purpose": ("macbrain_agent", "purpose"),
    "preference": ("human_user", "preference"),
    "note": ("general", "note"),
}


def make_memory_tools(memory: MemoryStore) -> list[Tool]:
    def remember_fact(
        value: str,
        subject: str = "general",
        attribute: str = "note",
        key: str | None = None,
        confidence: float = 1.0,
    ) -> ToolResult:
        clean_subject = subject.strip().lower()
        clean_attribute = " ".join(attribute.strip().split())
        if key and key.strip() in LEGACY_KEYS:
            clean_subject, clean_attribute = LEGACY_KEYS[key.strip()]
        if clean_subject not in SUBJECTS:
            return ToolResult(False, {"subjects": sorted(SUBJECTS)}, "Sujeto de memoria no permitido.")
        if not clean_attribute:
            return ToolResult(False, None, "El atributo de memoria está vacío.")
        slug = re.sub(r"[^a-z0-9_.-]+", "_", clean_attribute.lower()).strip("_.")
        clean_key = key.strip() if key and key.strip() else f"{clean_subject}.{slug}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", clean_key):
            return ToolResult(False, None, "La clave de memoria contiene caracteres inválidos.")
        clean_value = value.strip()
        if not clean_value:
            return ToolResult(False, None, "El valor de memoria está vacío.")

        memory.remember(
            clean_key,
            clean_value,
            subject=clean_subject,
            attribute=clean_attribute,
            confidence=confidence,
        )
        return ToolResult(True, {
            "key": clean_key,
            "subject": clean_subject,
            "attribute": clean_attribute,
            "value": clean_value,
        })

    def list_memory() -> ToolResult:
        facts = memory.load()
        return ToolResult(True, {"facts": facts, "count": len(facts)})

    def forget_fact(key: str, confirm: bool = False) -> ToolResult:
        clean_key = key.strip()
        if not confirm:
            return ToolResult(
                False,
                {"needs_confirmation": True, "key": clean_key},
                "Confirma explícitamente si quieres borrar este recuerdo.",
            )
        removed = memory.forget(clean_key)
        return ToolResult(True, {"key": clean_key, "removed": removed})

    return [
        Tool(
            name="remember_fact",
            description=(
                "Guarda un hecho semántico persistente. Debes identificar quién "
                "es el sujeto real: human_user es la persona que escribe; "
                "macbrain_agent es el asistente al que se habla como tú/ti; "
                "project es el proyecto mencionado."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "subject": {
                        "type": "string",
                        "enum": sorted(SUBJECTS),
                        "description": (
                            "human_user=persona que conversa; "
                            "macbrain_agent=este asistente; project=proyecto."
                        ),
                    },
                    "attribute": {
                        "type": "string",
                        "description": "Propiedad del sujeto, por ejemplo name, creator o purpose.",
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["value", "subject", "attribute"],
            },
            handler=remember_fact,
            category="memory",
            risk=ToolRisk.SENSITIVE,
        ),
        Tool(
            name="list_memory",
            description="Lista los recuerdos persistentes guardados.",
            parameters={"type": "object", "properties": {}},
            handler=list_memory,
            category="memory",
        ),
        Tool(
            name="forget_fact",
            description="Borra un recuerdo persistente solo con confirmación explícita.",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "confirm": {"type": "boolean"},
                },
                "required": ["key"],
            },
            handler=forget_fact,
            category="memory",
            risk=ToolRisk.SENSITIVE,
            confirmation=ConfirmationMode.ALWAYS,
        ),
    ]
