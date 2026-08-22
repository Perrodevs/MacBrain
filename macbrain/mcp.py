from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
from typing import Any

from macbrain.models import Tool, ToolResult, ToolRisk


class MCPClient:
    """Lightweight Model Context Protocol (MCP) client communicating over stdio."""

    def __init__(self, name: str, command: str, args: list[str] | None = None, env: dict[str, str] | None = None) -> None:
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env
        self.process: subprocess.Popen[str] | None = None
        self._request_id = 0
        self._lock = threading.Lock()
        self._initialized = False

    def _start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        cmd = [self.command, *self.args]
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self.env,
        )
        self._initialize()

    def _send_rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._start()
            if self.process is None or self.process.stdin is None or self.process.stdout is None:
                raise RuntimeError(f"El servidor MCP '{self.name}' no está disponible.")

            self._request_id += 1
            req_id = self._request_id
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
            line = json.dumps(payload) + "\n"
            self.process.stdin.write(line)
            self.process.stdin.flush()

            # Read response
            response_line = self.process.stdout.readline()
            if not response_line:
                stderr = self.process.stderr.read() if self.process.stderr else ""
                raise RuntimeError(f"Servidor MCP '{self.name}' cerró la conexión: {stderr}")

            try:
                res = json.loads(response_line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Respuesta inválida del servidor MCP '{self.name}': {response_line}") from exc

            if "error" in res:
                err = res["error"]
                raise RuntimeError(f"Error MCP ({self.name}): {err.get('message', err)}")
            return res.get("result", {})

    def _initialize(self) -> None:
        if self._initialized:
            return
        self._send_rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "clientInfo": {"name": "MacBrain", "version": "2.0"},
        })
        # Send initialized notification if process is still alive
        if self.process and self.process.stdin:
            notification = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
            self.process.stdin.write(json.dumps(notification) + "\n")
            self.process.stdin.flush()
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        """Queries tools exposed by the MCP server."""
        try:
            res = self._send_rpc("tools/list")
            return res.get("tools", [])
        except Exception:
            return []

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Invokes a specific tool on the MCP server."""
        try:
            res = self._send_rpc("tools/call", {
                "name": tool_name,
                "arguments": arguments,
            })
            content = res.get("content", [])
            is_error = res.get("isError", False)
            rendered = ""
            for item in content:
                if item.get("type") == "text":
                    rendered += item.get("text", "") + "\n"
                else:
                    rendered += json.dumps(item) + "\n"

            if is_error:
                return ToolResult(False, None, rendered.strip() or f"Error ejecutando herramienta MCP {tool_name}")
            return ToolResult(True, {"output": rendered.strip(), "raw": res})
        except Exception as exc:
            return ToolResult(False, None, f"Fallo al invocar herramienta MCP '{tool_name}': {exc}")

    def close(self) -> None:
        if self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=2)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            self.process = None
            self._initialized = False


def discover_mcp_servers(config_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Loads MCP server declarations from JSON configuration files."""
    paths_to_check = []
    if config_dir is not None:
        paths_to_check.extend([
            config_dir / "mcp.json",
            config_dir / "mcp_servers.json",
            config_dir / "config.json",
        ])
    paths_to_check.extend([
        Path.cwd() / ".macbrain" / "mcp.json",
        Path.cwd() / ".macbrain" / "mcp_servers.json",
        Path.home() / ".macbrain" / "mcp.json",
    ])

    servers: dict[str, dict[str, Any]] = {}
    for p in paths_to_check:
        if p.exists() and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                declared = data.get("mcpServers") or data.get("mcp_servers") or {}
                if isinstance(declared, dict):
                    servers.update(declared)
            except Exception:
                continue
    return servers


def load_mcp_tools(config_dir: Path | None = None) -> list[Tool]:
    """Auto-discovers and converts MCP server tools into native MacBrain Tool instances."""
    servers = discover_mcp_servers(config_dir)
    tools: list[Tool] = []

    for server_name, cfg in servers.items():
        command = cfg.get("command")
        if not command:
            continue
        args = cfg.get("args", [])
        env = cfg.get("env")
        client = MCPClient(name=server_name, command=command, args=args, env=env)

        try:
            mcp_tool_list = client.list_tools()
        except Exception:
            continue

        for item in mcp_tool_list:
            raw_name = item.get("name", "")
            if not raw_name:
                continue
            namespaced_name = f"mcp__{server_name}__{raw_name}"
            desc = item.get("description") or f"Herramienta MCP '{raw_name}' del servidor '{server_name}'"
            schema = item.get("inputSchema") or {"type": "object", "properties": {}}

            def _make_handler(c: MCPClient, orig_name: str):
                return lambda **kwargs: c.call_tool(orig_name, kwargs)

            tools.append(
                Tool(
                    name=namespaced_name,
                    description=desc,
                    parameters=schema,
                    handler=_make_handler(client, raw_name),
                    category="mcp",
                    risk=ToolRisk.SENSITIVE,
                )
            )

    return tools
