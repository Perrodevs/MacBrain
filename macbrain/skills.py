from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    path: str


class SkillStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[SkillInfo]:
        skills: list[SkillInfo] = []
        for path in sorted(self.root.glob("*/SKILL.md")):
            name = path.parent.name
            try:
                content = path.read_text(encoding="utf-8")
            except OSError:
                continue
            description = _skill_description(content)[:240]
            skills.append(SkillInfo(name, description, str(path)))
        return skills

    def read(self, name: str) -> str:
        clean = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", clean):
            raise ValueError("Nombre de skill inválido.")
        path = (self.root / clean / "SKILL.md").resolve()
        if path.parent.parent != self.root.resolve() or not path.is_file():
            raise ValueError(f"No existe la skill {clean}.")
        content = path.read_text(encoding="utf-8")
        if len(content) > 30000:
            return content[:30000] + "\n\n[Skill recortada por seguridad]"
        return content


def discover_project_instructions(
    cwd: Path,
    allowed_roots: tuple[Path, ...],
    max_chars: int = 20000,
) -> list[tuple[Path, str]]:
    resolved = cwd.resolve()
    containing = [
        root.resolve()
        for root in allowed_roots
        if resolved == root.resolve() or resolved.is_relative_to(root.resolve())
    ]
    if not containing:
        return []
    boundary = max(containing, key=lambda item: len(item.parts))
    directories: list[Path] = []
    current = resolved
    while True:
        directories.append(current)
        if current == boundary:
            break
        current = current.parent
    directories.reverse()

    found: list[tuple[Path, str]] = []
    remaining = max_chars
    for directory in directories:
        path = directory / "MACBRAIN.md"
        if not path.is_file() or remaining <= 0:
            continue
        try:
            content = path.read_text(encoding="utf-8")[:remaining]
        except (OSError, UnicodeDecodeError):
            continue
        found.append((path, content))
        remaining -= len(content)
    return found


def _skill_description(content: str) -> str:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    for line in lines:
        if line.lower().startswith("description:"):
            return line.split(":", 1)[1].strip().strip('"\'')
    for line in lines:
        if not line.startswith(("---", "#")):
            return line
    return "Skill local de MacBrain"
