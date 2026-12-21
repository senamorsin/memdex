"""Exercise the private LaMa bridge without a GPU, network or catalogue."""

import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from src.editor import Edit
from src.lama_bridge import ENDPOINT, MAX_BYTES, RemoteLama, connect, private_router

INFO = {"name": "LaMa", "device": "cuda", "workers": 6, "gpus": 3}
SIZE = (512, 512)
PNG = {"Content-Type": "image/png"}


def encode(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


class LamaBridgeTests(unittest.TestCase):
    def setUp(self):
        private = FastAPI()
        private.include_router(private_router)
        self.gpu = Mock()
        private.state.edits = SimpleNamespace(generate=self.gpu)
        self.client = TestClient(private)
        self.addCleanup(self.client.close)
        self.cpu = Mock(configured=True, font="local.ttf")
        self.remote = RemoteLama(self.client, INFO, self.cpu)
        self.square = Image.new("RGB", SIZE, (15, 98, 251))
        self.square.paste((147, 38, 4), (32, 96, 320, 450))
        self.mask = Image.new("L", SIZE)
        self.mask.paste(255, (128, 128, 384, 384))
        self.mask.putpixel((127, 128), 72)

    def test_round_trip_preserves_rgb_and_mask_even_under_zero_alpha(self):
        expected = ImageOps.invert(self.square)
        self.gpu.inpaint.return_value = expected
        responses = []
        self.client.event_hooks["response"].append(responses.append)
        restored = self.remote.inpaint(self.square, self.mask)
        self.gpu.inpaint.assert_called_once()
        rgb, mask = self.gpu.inpaint.call_args.args
        self.assertEqual((rgb.mode, mask.mode, restored.mode), ("RGB", "L", "RGB"))
        self.assertEqual(rgb.tobytes(), self.square.tobytes())
        self.assertEqual(mask.tobytes(), self.mask.tobytes())
        self.assertEqual(restored.tobytes(), expected.tobytes())
        self.assertEqual(responses[0].headers["content-type"], "image/png")
        self.assertEqual(responses[0].headers["cache-control"], "no-store")
        self.cpu.inpaint.assert_not_called()

    def test_replacement_text_stays_on_lan_host(self):
        self.gpu.inpaint.return_value = ImageOps.invert(self.square)
        requests = []
        self.client.event_hooks["request"].append(requests.append)
        source = encode(self.square)
        texts = ["Private label 7319", "Другая подпись"]
        with patch("src.lama.typeset") as typeset:
            for text in texts:
                edit = Edit(text=text, left=0.25, top=0.25, right=0.75, bottom=0.75)
                self.remote(io.BytesIO(source), edit)
            self.assertEqual([c.args[1] for c in typeset.call_args_list], texts)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0].content, requests[1].content)
        self.assertEqual(requests[0].headers, requests[1].headers)
        for request, text in zip(requests, texts, strict=True):
            self.assertEqual(
                (request.method, request.url.raw_path), ("POST", ENDPOINT.encode())
            )
            self.assertEqual(request.headers["content-type"], "image/png")
            self.assertNotIn(text.encode(), request.content)
            with Image.open(io.BytesIO(request.content)) as tile:
                self.assertEqual(
                    (tile.format, tile.mode, tile.size), ("PNG", "RGBA", SIZE)
                )
                self.assertEqual(tile.convert("RGB").tobytes(), self.square.tobytes())
                self.assertFalse(tile.text)

    def test_invalid_requests_never_reach_model(self):
        for body, mime, status in (
            (b"", "image/png", 422),
            (b"not a PNG", "image/png", 422),
            (encode(self.square, "JPEG"), "image/png", 422),
            (encode(self.square), "image/png", 422),
            (encode(Image.new("RGBA", (511, 512))), "image/png", 422),
            (encode(Image.new("RGBA", SIZE)), "application/octet-stream", 415),
            (bytes(MAX_BYTES + 1), "image/png", 413),
        ):
            with self.subTest(length=len(body), mime=mime, expected=status):
                response = self.client.post(
                    ENDPOINT, content=body, headers={"Content-Type": mime}
                )
                self.assertEqual(response.status_code, status)
        self.gpu.inpaint.assert_not_called()

    def test_private_route_absent_from_public_app(self):
        from src.api import app

        client = TestClient(app)
        self.addCleanup(client.close)
        response = client.post(
            ENDPOINT, content=encode(Image.new("RGBA", SIZE)), headers=PNG
        )
        self.assertEqual(response.status_code, 404)

    def test_outage_after_connection_uses_original_inputs_on_cpu(self):
        def transport(request):
            if request.method == "GET" and request.url.path == "/api/editor":
                return httpx.Response(200, json=INFO)
            raise httpx.ConnectError("socket lost", request=request)

        with patch("httpx.HTTPTransport", return_value=httpx.MockTransport(transport)):
            model = connect("test.sock", self.cpu)
        self.addCleanup(model.close)
        self.assertIsInstance(model, RemoteLama)
        self.assertEqual((model.gpus, model.workers), (3, 6))
        with self.assertLogs("src.lama_bridge", level="WARNING"):
            result = model.inpaint(self.square, self.mask)
        self.assertIs(result, self.cpu.inpaint.return_value)
        self.cpu.inpaint.assert_called_once_with(self.square, self.mask)
        self.cpu.configured = False
        with self.assertRaises(httpx.ConnectError):
            model.inpaint(self.square, self.mask)
        self.cpu.inpaint.assert_called_once()

    def test_outage_at_startup_selects_cpu(self):
        def unavailable(request):
            raise httpx.ConnectError("socket unavailable", request=request)

        with patch(
            "httpx.HTTPTransport", return_value=httpx.MockTransport(unavailable)
        ):
            with self.assertLogs("src.lama_bridge", level="WARNING"):
                self.assertIs(connect("test.sock", self.cpu), self.cpu)
            self.cpu.configured = False
            with self.assertRaises(httpx.ConnectError):
                connect("test.sock", self.cpu)
