"""FLUX worker admission and failure handling without CUDA."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from PIL import Image

from experiments import flux_worker as worker


class WorkerTests(unittest.TestCase):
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
