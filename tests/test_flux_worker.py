"""FLUX worker admission and failure handling without CUDA."""

import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from experiments import flux_worker as worker


def reference(color="red", size=(1024, 512), fmt="JPEG"):
    data = io.BytesIO()
    Image.new("RGB", size, color).save(data, format=fmt)
    return base64.b64encode(data.getvalue()).decode("ascii")


class WorkerTests(unittest.TestCase):
    def test_seed_boundaries_replay_and_random_default(self):
        pipe = Mock(return_value=[Image.new("RGB", (768, 768), "green")])
        with (
            TestClient(worker.app) as client,
            patch.object(worker.app, "state", SimpleNamespace(pipe=pipe)),
            patch.object(worker, "space", return_value=True),
            patch.object(worker, "secrets") as random,
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_reserved", return_value=0),
            patch("torch.cuda.max_memory_allocated", return_value=0),
        ):
            self.assertIs(client.get("/health").json()["supports_seed"], True)
            random.randbits.side_effect = [51, 82]
            for seed in (0, 2**63 - 1, 0, None, None):
                body = {"prompt": "Two circles"}
                if seed is not None:
                    body["seed"] = seed
                response = client.post("/render", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], "image/png")
                self.assertEqual(response.headers["cache-control"], "no-store")
                if seed is None:
                    self.assertNotIn("X-Memdex-Seed", response.headers)
                else:
                    self.assertEqual(response.headers["X-Memdex-Seed"], str(seed))
            random.randbits.assert_has_calls([call(63), call(63)])
        generators = [c.kwargs["generator"] for c in pipe.call_args_list]
        self.assertEqual(
            [g.initial_seed() for g in generators], [0, 2**63 - 1, 0, 51, 82]
        )
        self.assertIsNot(generators[0], generators[2])

    def test_invalid_seed_rejected_before_render_without_echoing_input(self):
        with (
            TestClient(worker.app) as client,
            patch.object(worker, "space", return_value=False) as space,
        ):
            for seed in (-1, 2**63, 1.0, 0.5, "17", True, False, None):
                with self.subTest(seed=seed):
                    response = client.post(
                        "/render", json={"prompt": "private text", "seed": seed}
                    )
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.content, b"")
                    self.assertNotIn("X-Memdex-Seed", response.headers)
            space.assert_not_called()

    def test_reference_input_is_bounded_and_not_echoed(self):
        image = reference()
        with (
            TestClient(worker.app) as client,
            patch.object(worker.app, "state", SimpleNamespace(pipe=Mock())) as state,
            patch.object(worker, "space", return_value=True),
        ):
            self.assertEqual(client.get("/health").json()["max_images"], 2)
            for images in (
                [image] * 3,
                ["!" * 16],
                ["a" * (worker.MAX_BASE64 + 1)],
                [reference(fmt="PNG")],
                [reference(size=(100, 1025))],
                [image[:-120]],
            ):
                response = client.post(
                    "/render", json={"prompt": "private text", "images": images}
                )
                self.assertEqual(response.status_code, 422)
                self.assertLess(len(response.content), 100)
                self.assertNotIn("private text", response.text)
                self.assertFalse(worker.lock.locked())
            state.pipe.assert_not_called()

    def test_reference_order_and_unconditioned_requests(self):
        pipe = Mock(return_value=[Image.new("RGB", (768, 768), "green")])
        first = reference()
        second = reference("blue", size=(211, 659))
        with (
            patch.object(worker.app, "state", SimpleNamespace(pipe=pipe)),
            patch.object(worker, "space", return_value=True),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_reserved", return_value=0),
            patch("torch.cuda.max_memory_allocated", return_value=0),
        ):
            for refs in ([first, second], [], [first]):
                response = worker.render(
                    worker.Render(prompt="Two circles", images=refs)
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-store")
        pair, text, single = (call.kwargs for call in pipe.call_args_list)
        red, blue = pair["image"]
        self.assertEqual(red.size, (384, 192))
        self.assertEqual(blue.size, (128, 384))
        self.assertEqual(blue.mode, "RGB")
        self.assertGreater(red.getpixel((1, 1))[0], 240)
        self.assertGreater(blue.getpixel((1, 1))[2], 240)
        self.assertNotIn("image", text)
        self.assertEqual(single["image"][0].size, (512, 256))
        self.assertEqual((single["height"], single["width"]), (768, 768))

    def test_gpu_budget_counts_own_cache_but_not_other_jobs(self):
        for low_vram, needed in ((False, 14 * 1024**3), (True, worker.LOW_VRAM_LIMIT)):
            with (
                patch.object(worker, "LOW_VRAM", low_vram),
                patch("torch.cuda.mem_get_info") as memory,
                patch("torch.cuda.memory_reserved", return_value=2**30),
            ):
                memory.return_value = (needed - 2**30 - 1, 16 * 1024**3)
                self.assertFalse(worker.health()["available"])
                memory.return_value = (needed - 2**30, 16 * 1024**3)
                self.assertTrue(worker.health()["available"])

    def test_invalid_images_release_lock_without_returning_a_blank_meme(self):
        pipe = Mock(
            side_effect=[
                [Image.new("RGB", (768, 768), "black")],
                FloatingPointError("invalid value encountered in cast"),
                [Image.new("RGB", (768, 768), "green")],
            ]
        )
        data = worker.Render(prompt="A green apple")
        with (
            patch.object(worker.app, "state", SimpleNamespace(pipe=pipe)),
            patch.object(worker, "space", return_value=True),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_reserved", return_value=0),
            patch("torch.cuda.max_memory_allocated", return_value=0),
            self.assertLogs("uvicorn.error", level="ERROR"),
        ):
            for _ in range(2):
                with self.assertRaises(HTTPException) as error:
                    worker.render(data)
                self.assertEqual(error.exception.status_code, 503)
                self.assertFalse(worker.lock.locked())
            self.assertEqual(worker.render(data).media_type, "image/png")
