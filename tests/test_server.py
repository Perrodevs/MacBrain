from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from macbrain.server import MacBrainSocketServer


class SocketServerTests(unittest.TestCase):
    def test_socket_server_ping_and_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = Path(tmp) / "test_macbrain.sock"

            with patch("macbrain.llm.LMStudioClient.model_catalog", return_value=[{"id": "test", "name": "test"}]):
                server = MacBrainSocketServer(socket_path=sock_path)
                server_thread = threading.Thread(target=server.start, daemon=True)
                server_thread.start()

                # Wait for socket to appear
                for _ in range(50):
                    if sock_path.exists():
                        break
                    time.sleep(0.05)

                self.assertTrue(sock_path.exists())

                # Connect client
                client_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client_sock.connect(str(sock_path))
                reader = client_sock.makefile("r", encoding="utf-8")
                writer = client_sock.makefile("w", encoding="utf-8")

                # Test Ping
                writer.write(json.dumps({"action": "ping"}) + "\n")
                writer.flush()
                res = json.loads(reader.readline())
                self.assertEqual(res.get("type"), "pong")
                self.assertTrue(res.get("ok"))

                # Test List Sessions
                writer.write(json.dumps({"action": "list_sessions"}) + "\n")
                writer.flush()
                res_sessions = json.loads(reader.readline())
                self.assertEqual(res_sessions.get("type"), "sessions")
                self.assertIn("sessions", res_sessions)

                client_sock.close()
                server.stop()


if __name__ == "__main__":
    unittest.main()
