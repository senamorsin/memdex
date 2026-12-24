"""Transport selection for the optional local text models."""

import json
import os
import socketserver
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import patch

from src import local_llm


class Reply(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body["model"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"choices":[{"message":{"content":"{}"}}]}')

    def log_message(self, *args):
        pass


def request(**kwargs):
    return local_llm.complete(
        "System",
        "User",
        name="test",
        schema={"type": "object"},
        temperature=0,
        max_tokens=8,
        timeout=1,
        **kwargs,
    )


@unittest.skipUnless(hasattr(socketserver, "UnixStreamServer"), "requires Unix sockets")
class LocalSocketTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, MEMDEX_LLM_SOCKET_DIR=self.directory))
        self.enterContext(
            patch("src.local_llm.httpx.post", side_effect=AssertionError("TCP request"))
        )

    def serve(self, name):
        path = str(Path(self.directory, name))
        server = self.enterContext(socketserver.UnixStreamServer(path, Reply))
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return server.requests

    def test_creative_and_pose_requests_reach_different_private_sockets(self):
        gemma = self.serve("gemma.sock")
        qwen = self.serve("qwen.sock")
        expected = [("/v1/chat/completions", "memdex-ideas")]
        self.assertEqual(request(creative=True), {})
        self.assertEqual(gemma, expected)
        self.assertFalse(qwen)
        self.assertEqual(request(), {})
        self.assertEqual(qwen, expected)

    def test_missing_gemma_only_falls_back_to_private_qwen_for_ideas(self):
        qwen = self.serve("qwen.sock")
        with self.assertRaises(RuntimeError):
            request(creative=True, allow_fallback=False)
        self.assertFalse(qwen)
        self.assertEqual(request(creative=True), {})
        self.assertEqual(len(qwen), 1)

    def test_absent_models_never_use_tcp_in_socket_mode(self):
        with self.assertRaises(RuntimeError):
            request(creative=True)

    def test_refuse_socket_in_shared_directory(self):
        requests = self.serve("qwen.sock")
        Path(self.directory).chmod(0o755)
        with self.assertRaises(RuntimeError):
            request()
        self.assertFalse(requests)
