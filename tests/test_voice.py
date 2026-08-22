from __future__ import annotations

import unittest

from macbrain.voice import extract_wake_request


class VoiceTests(unittest.TestCase):
    def test_extract_wake_request(self) -> None:
        self.assertEqual(
            extract_wake_request("Jarvis abre Spotify"),
            "abre Spotify",
        )

    def test_extract_wake_request_requires_wake_word(self) -> None:
        self.assertIsNone(extract_wake_request("abre Spotify"))

if __name__ == "__main__":
    unittest.main()
