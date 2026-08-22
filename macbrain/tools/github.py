from __future__ import annotations

import json
import shutil

from macbrain.config import Settings
from macbrain.models import Tool, ToolResult
from macbrain.subprocess_utils import run_command


def _gh_available() -> bool:
    return shutil.which("gh") is not None


def _run_gh(
    args: list[str],
    settings: Settings,
    *,
    timeout: int = 25,
) -> ToolResult:
    if not _gh_available():
        return ToolResult(
            False,
            None,
            "GitHub CLI no está instalada. Usa: brew install gh",
        )

    result = run_command(
        ["gh", *args],
        timeout=timeout,
        max_output_chars=settings.max_output_chars,
    )
    if result.returncode != 0:
        return ToolResult(False, None, result.stderr or result.stdout)
    return ToolResult(True, result.stdout)


def _parse_json_output(result: ToolResult) -> ToolResult:
    if not result.ok:
        return result
    try:
        return ToolResult(True, json.loads(str(result.output) or "[]"))
    except json.JSONDecodeError:
        return ToolResult(False, None, "GitHub CLI devolvió JSON inválido.")


def make_github_tools(settings: Settings) -> list[Tool]:
    def github_auth_status() -> ToolResult:
        return _run_gh(["auth", "status"], settings)

    def github_list_repositories(
        owner: str | None = None,
        limit: int = 30,
    ) -> ToolResult:
        safe_limit = max(1, min(int(limit), 100))
        args = ["repo", "list"]
        if owner:
            args.append(owner.strip())
        args.extend(
            [
                "--limit",
                str(safe_limit),
                "--json",
                "nameWithOwner,description,isPrivate,updatedAt,url",
            ]
        )
        return _parse_json_output(_run_gh(args, settings))

    def github_list_pull_requests(
        repository: str,
        limit: int = 20,
        state: str = "open",
    ) -> ToolResult:
        safe_limit = max(1, min(int(limit), 100))
        safe_state = state if state in {"open", "closed", "merged", "all"} else "open"
        args = [
            "pr",
            "list",
            "--repo",
            repository.strip(),
            "--limit",
            str(safe_limit),
            "--state",
            safe_state,
            "--json",
            "number,title,state,author,updatedAt,url",
        ]
        return _parse_json_output(_run_gh(args, settings))

    def github_list_issues(
        repository: str,
        limit: int = 20,
        state: str = "open",
    ) -> ToolResult:
        safe_limit = max(1, min(int(limit), 100))
        safe_state = state if state in {"open", "closed", "all"} else "open"
        args = [
            "issue",
            "list",
            "--repo",
            repository.strip(),
            "--limit",
            str(safe_limit),
            "--state",
            safe_state,
            "--json",
            "number,title,state,author,updatedAt,url",
        ]
        return _parse_json_output(_run_gh(args, settings))

    return [
        Tool(
            name="github_auth_status",
            description="Comprueba si GitHub CLI está instalada y autenticada.",
            parameters={"type": "object", "properties": {}},
            handler=github_auth_status,
        ),
        Tool(
            name="github_list_repositories",
            description="Lista repositorios de GitHub del usuario autenticado o de un propietario.",
            parameters={
                "type": "object",
                "properties": {
                    "owner": {"type": ["string", "null"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            handler=github_list_repositories,
        ),
        Tool(
            name="github_list_pull_requests",
            description="Lista pull requests de un repositorio GitHub.",
            parameters={
                "type": "object",
                "properties": {
                    "repository": {
                        "type": "string",
                        "description": "Formato propietario/repositorio.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "state": {
                        "type": "string",
                        "enum": ["open", "closed", "merged", "all"],
                    },
                },
                "required": ["repository"],
            },
            handler=github_list_pull_requests,
        ),
        Tool(
            name="github_list_issues",
            description="Lista issues de un repositorio GitHub.",
            parameters={
                "type": "object",
                "properties": {
                    "repository": {
                        "type": "string",
                        "description": "Formato propietario/repositorio.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "state": {
                        "type": "string",
                        "enum": ["open", "closed", "all"],
                    },
                },
                "required": ["repository"],
            },
            handler=github_list_issues,
        ),
    ]
