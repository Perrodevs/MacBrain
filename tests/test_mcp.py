from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from macbrain.mcp import MCPClient, discover_mcp_servers, load_mcp_tools


class MCPTests(unittest.TestCase):
    def test_discover_mcp_servers_reads_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            mcp_file = config_dir / "mcp.json"
            mcp_file.write_text(
                json.dumps({
                    "mcpServers": {
                        "sqlite_db": {
                            "command": "python",
                            "args": ["-m", "mcp_sqlite"],
                        }
                    }
                }),
                encoding="utf-8",
            )

            servers = discover_mcp_servers(config_dir)
            self.assertIn("sqlite_db", servers)
            self.assertEqual(servers["sqlite_db"]["command"], "python")

    def test_mcp_client_rpc_interaction(self) -> None:
        client = MCPClient("test_server", "mock_cmd")

        # Mock initialize and tools/list
        def fake_send_rpc(method: str, params=None):
            if method == "initialize":
                return {"protocolVersion": "2024-11-05"}
            if method == "tools/list":
                return {
                    "tools": [
                        {
                            "name": "query_records",
                            "description": "Queries sqlite records",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"sql": {"type": "string"}},
                            },
                        }
                    ]
                }
            if method == "tools/call":
                return {
                    "content": [{"type": "text", "text": "result row 1"}],
                    "isError": False,
                }
            return {}

        with patch.object(client, "_send_rpc", side_effect=fake_send_rpc):
            tools = client.list_tools()
            self.assertEqual(len(tools), 1)
            self.assertEqual(tools[0]["name"], "query_records")

            result = client.call_tool("query_records", {"sql": "SELECT 1"})
            self.assertTrue(result.ok)
            self.assertEqual(result.output["output"], "result row 1")

    def test_load_mcp_tools_registers_native_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            (config_dir / "mcp.json").write_text(
                json.dumps({
                    "mcpServers": {
                        "demo": {"command": "python", "args": ["-m", "demo"]}
                    }
                }),
                encoding="utf-8",
            )

            with patch("macbrain.mcp.MCPClient.list_tools", return_value=[
                {"name": "fetch_info", "description": "Fetches info", "inputSchema": {"type": "object"}}
            ]):
                tools = load_mcp_tools(config_dir)
                self.assertEqual(len(tools), 1)
                self.assertEqual(tools[0].name, "mcp__demo__fetch_info")
                self.assertEqual(tools[0].category, "mcp")


if __name__ == "__main__":
    unittest.main()
