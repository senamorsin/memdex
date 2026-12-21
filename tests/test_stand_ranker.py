import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from experiments import validation5000_chopper as benchmark
from experiments.stand_ranker import StandHybrid, make_chopper
from src.fusion import refine


class StandHybridTests(unittest.TestCase):
    def setUp(self):
        image = {"method": "z", "weights": {"image": 1}}
        spec = {
            "candidate_count": 100,
            "pool": image,
            "rank": image,
            "depth": 20,
            "alpha": 0.25,
            "keep_first": True,
            "batch_size": 4,
        }
        ids = [f"m{i}" for i in range(100)]
        mat = np.arange(100, dtype=np.float32)[:, None]
        self.index = StandHybrid(spec, ids, {"image": (ids, mat)})

    def test_one_call_for_prefix_and_unchanged_tail(self):
        ids, scores = self.index.retrieve(None, np.ones(1))
        records = {k: {"ocr_raw": k, "caption": "кот"} for k in ids[:20]}
        model = Mock()
        logits = np.zeros(20, dtype=np.float32)
        logits[3] = 1
        model.score.return_value = logits
        ranked = self.index.rerank("мем", ids, scores, model, records)
        model.score.assert_called_once_with("мем", [f"{k}\nкот" for k in ids[:20]])
        order = refine(scores, logits, 20, 0.25, True)
        self.assertEqual(ranked[:20], [ids[i] for i in order])
        self.assertEqual(ranked[:2], [ids[0], ids[3]])
        self.assertEqual(ranked[20:], ids[20:])
        self.assertCountEqual(ranked, ids)

    def test_emotion_shortlist_is_never_padded(self):
        for n in (0, 1, 19, 20):
            with self.subTest(n=n):
                allowed = set(self.index.ids[:n])
                ids, scores = self.index.retrieve(None, np.ones(1), allowed=allowed)
                model = Mock()
                model.score.return_value = np.zeros(20)
                records = {k: {"caption": k} for k in allowed}
                ranked = self.index.rerank("мем", ids, scores, model, records)
                self.assertEqual(ranked, ids)
                self.assertCountEqual(ranked, allowed)
                if n == 20:
                    model.score.assert_called_once_with("мем", ids)
                else:
                    model.score.assert_not_called()

    def test_bad_model_output_is_detected_before_blending(self):
        ids, scores = self.index.retrieve(None, np.ones(1))
        model = Mock()
        for logits in (np.zeros(19), np.full(20, np.nan)):
            model.score.return_value = logits
            with self.assertRaisesRegex(ValueError, "passage scores"):
                self.index.rerank("мем", ids, scores, model, {k: {} for k in ids})


class StandLoaderTests(unittest.TestCase):
    def test_device_precision_and_model_integrity_without_cuda(self):
        import torch

        package = Mock(__version__="0.1.12")
        loader = package.Chopper.from_pretrained
        digest = hashlib.sha256(b"").hexdigest()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "mmbert-base"
            (base / "encoder").mkdir(parents=True)
            for name in (
                "encoder/model.safetensors",
                "encoder/tokenizer.json",
                "heads.safetensors",
            ):
                (base / name).touch()
            with (
                patch.multiple(
                    benchmark,
                    MODEL=root,
                    WEIGHTS=digest,
                    TOKENIZER=digest,
                    HEADS=digest,
                ),
                patch.object(sys, "path", sys.path.copy()),
                patch.dict(sys.modules, {"chopper_rag": package}),
                patch.object(torch.cuda, "get_device_capability") as capability,
            ):
                for device, sm, dtype in (
                    ("cpu", None, torch.float32),
                    ("cuda", (7, 5), torch.float16),
                    ("cuda:1", (8, 6), torch.bfloat16),
                ):
                    with self.subTest(device=device):
                        capability.return_value = sm
                        model = make_chopper(device)
                        self.assertIsInstance(model, benchmark.Chopper)
                        loader.assert_called_once_with(
                            repo=str(root.resolve()),
                            variant="base",
                            device=device,
                            dtype=dtype,
                            window_chars=None,
                        )
                        loader.reset_mock()
                (base / "heads.safetensors").write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "checksum"):
                    make_chopper()
                loader.assert_not_called()
