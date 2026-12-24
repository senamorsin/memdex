"""Exercise a synthetic four-source release without loading models or serving files."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image

from src import api
from src import final_catalogue as final
from src.facets import Catalogue
from src.watermark_filter import snapshot


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vectors(model, n, axis=0):
    matrix = np.zeros((n, final.DIMENSIONS[model]), np.float32)
    matrix[:, axis] = 1
    return matrix


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class FinalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.folder = final.CURRENT
        self.folder.mkdir(parents=True)
        self.manifest = self.folder / "manifest.json"
        self.source = Path("original.parquet")
        self.public = {"retired": "a" * 64, "kept": "b" * 64}
        pq.write_table(
            pa.Table.from_pylist(
                [{"id": k, "sha256": sha} for k, sha in self.public.items()]
            ),
            self.source,
        )
        self.images = Path("data/final/images").resolve()
        self.enterContext(patch.object(final, "IMAGES", self.images))
        data = io.BytesIO()
        Image.new("RGB", (16, 16)).save(data, format="JPEG")
        sha = hashlib.sha256(data.getvalue()).hexdigest()
        self.image = self.images / "memachh" / f"{sha}.jpg"
        self.image.parent.mkdir(parents=True)
        self.image.write_bytes(data.getvalue())
        self.key = "ext-" + sha
        self.row = {
            "id": self.key,
            "sha256": sha,
            "image_path": str(self.image),
            "source": "memachh",
            "ocr_raw": "special",
            "caption": "special",
            "meaning": None,
            "language": "en",
            "source_url": "private",
            "visible": True,
            "adult": None,
            "review": None,
        }
        for model in final.DIMENSIONS:
            matrix = vectors(model, 1)
            if model.endswith("_desc"):
                matrix[0, :3] = [0.6, 0, 0.8]
            np.save(self.folder / (model + ".npy"), matrix)
        self.write_rows([self.row])

    def write_rows(self, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.folder / "extra.parquet")
        self.sign()

    def sign(self, **changes):
        save(
            self.manifest,
            {
                "version": 2,
                "snapshot": snapshot(self.public),
                "base_excluded": ["retired"],
                "files": {name: digest(self.folder / name) for name in final.FILES},
                **changes,
            },
        )

    def load(self):
        return final.load(Catalogue(None, self.public), self.public, self.source)

    def test_missing_and_stale(self):
        self.manifest.unlink()
        self.assertIsNone(self.load())
        for changes in [
            {"snapshot": "stale"},
            {"files": {}},
            {"version": 1},
            {"version": True},
            {"base_excluded": ["other"]},
            {"base_excluded": ["retired", "retired"]},
        ]:
            self.sign(**changes)
            with self.assertRaises(ValueError):
                self.load()
        self.sign()
        for name in final.FILES:
            path = self.folder / name
            previous = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "digest"):
                self.load()
            path.write_bytes(previous)

    def test_reject_bad_vectors(self):
        for matrix in [
            np.zeros((1, 1024)),
            np.full((1, 1024), np.nan),
            vectors("bge", 2),
            vectors("nf4", 1),
        ]:
            np.save(self.folder / "bge.npy", matrix)
            self.sign()
            with self.assertRaisesRegex(ValueError, "vectors"):
                self.load()

    def test_reject_bad_approvals_duplicate_and_unsafe_paths(self):
        link = self.images / "dead_cat_part1"
        link.symlink_to(self.image.parent)
        for change in [
            {"id": "wrong"},
            {"visible": False},
            {"adult": False},
            {"review": []},
            {"adult_evidence": ["hold"]},
            {"source": "somewhere"},
            {"source": "dead_cat_part1"},
            {"source": link.name, "image_path": str(link / self.image.name)},
            {"image_path": str(self.image.relative_to(Path.cwd()))},
            {"image_path": str(self.image.parent / ".." / "memachh" / self.image.name)},
            {"id": "ext-" + "a" * 64, "sha256": "a" * 64},
        ]:
            self.write_rows([{**self.row, **change}])
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load()
        self.write_rows([self.row, self.row])
        with self.assertRaises(ValueError):
            self.load()
        self.write_rows([self.row])
        self.image.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.load()

    def test_only_exact_private_paths_can_be_served(self):
        for path in [
            self.image.with_name("other.jpg"),
            self.image.with_suffix(".jpeg"),
            self.image.parent / "parts" / self.image.name,
            Path.cwd() / "Downloads" / "memachh" / self.image.name,
        ]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.image.read_bytes())
            with self.subTest(path=path), self.assertRaises(ValueError):
                final.image_bytes(path, self.row["sha256"])

    def build_search(self):
        keys = ["retired", "alias", "blocked"] + [str(i) for i in range(100)]
        cleared = {k: hashlib.sha256(k.encode()).hexdigest() for k in keys}
        self.public = {k: cleared[k] for k in keys if k not in ("alias", "blocked")}
        self.sign()
        rows = [
            {
                **self.row,
                "id": k,
                "sha256": cleared[k],
                "visible": k != "blocked",
                "audience": ["group"],
                "mood": None,
                "templates": None,
                "tags": None,
                "use_cases": None,
                "ocr_raw": "other",
                "caption": "other",
                "ocr_clean": "other",
                "reported": False,
                "copies": [{"id": "alias", "sha256": cleared["alias"]}]
                if k == "retired"
                else [],
            }
            for k in keys
        ]
        table = pa.Table.from_pylist(rows)
        Path("data/full").mkdir(parents=True)
        pq.write_table(table, self.source)
        pq.write_table(table, api.FACETS_PATH)
        pq.write_table(
            pa.Table.from_pylist([r for r in rows if r["id"] != "alias"]),
            api.duplicates.UNIQUE,
        )
        spec = {"model": "nf4", "vlm": "demo", "ocr": "demo"}
        save(
            Path("artifacts/indexes/full/meta.json"),
            {
                **spec,
                "scope": "full",
                "method": "mix40",
                "file": str(self.source),
                "vectors": "nf4",
                "canonical": {"model": "bge", "vectors": "bge"},
                "fields": ["ocr", "desc"],
            },
        )
        for model in ("mistral", "nf4", "bge"):
            if model == "mistral":
                folders = [Path("artifacts/embeddings/mistral/full")]
                save(folders[0] / "meta.json", {"method": "demo", "dimension": 1024})
            else:
                folders = [Path(model) / f for f in ("ocr", "desc", "caption")]
            for folder in folders:
                save(folder / "ids.json", keys)
                np.save(folder / "vectors.npy", vectors(model, len(keys), axis=1))
        save(
            Path("experiments/rerank_frozen.json"),
            {**spec, "mix": 40, "top_k": 2, "alpha": 0.1},
        )
        pool = {"method": "z", "weights": {"nf40": 1, "image": 1, "nf_caption": 1}}
        save(
            Path("experiments/fusion_frozen.json"),
            {
                "backbone": spec,
                "visual": "demo",
                "pool": pool,
                "rank": pool,
                "candidate_count": 100,
                "depth": 2,
                "batch_size": 2,
                "alpha": 0.25,
                "keep_first": True,
            },
        )
        self.enterContext(patch.object(api.clearance, "screened", return_value=cleared))
        self.enterContext(patch.dict("os.environ", {"MEMDEX_CONTENT_FILTER": "1"}))
        self.enterContext(patch.object(api, "load_encoder"))
        reranker = self.enterContext(patch("src.rerank.Reranker")).return_value
        reranker.rerank.side_effect = lambda q, ids, *args: ids
        reranker.score.side_effect = lambda q, ids, records: np.zeros(len(ids))
        self.enterContext(
            patch.object(
                api.Search,
                "encode_query",
                lambda s, q, name=None: vectors(name or s.meta["model"], 1)[0],
            )
        )

    def chopper_fixture(self):
        import torch

        self.build_search()
        profile = Path("experiments/fusion_frozen.json")
        save(profile, {**json.loads(profile.read_text()), "depth": 20})
        self.enterContext(
            patch.dict(
                "os.environ",
                {"CUDA_VISIBLE_DEVICES": "0", "MEMDEX_FUSION_RERANKER": "auto"},
            )
        )
        loader = self.enterContext(patch("experiments.stand_ranker.make_chopper"))
        loader.return_value.engine.encoder.dtype = torch.bfloat16
        loader.return_value.score.return_value = np.arange(20, dtype=np.float32)
        return loader

    def test_live_chopper_without_edge_weights(self):
        loader = self.chopper_fixture()
        engine = api.Search("full")
        loader.assert_called_once_with("cuda")
        model = loader.return_value
        model.score.assert_called_once()
        model.score.reset_mock()
        before = engine.search("special", "candidates", 100)
        model.score.assert_not_called()
        after = engine.search("special", "auto", 100)
        model.score.assert_called_once()
        self.assertEqual(len(model.score.call_args.args[1]), 20)
        self.assertEqual(after[0], before[0])
        self.assertCountEqual(after[:20], before[:20])
        self.assertNotEqual(after[:20], before[:20])
        self.assertEqual(after[20:], before[20:])
        self.assertIsNone(engine.reranker)
        with patch.object(api.app.state, "search", engine, create=True):
            client = TestClient(api.app)
            self.addCleanup(client.close)
            info = client.get("/api/info").json()
        self.assertEqual(info["fusion_reranker"], "chopper")
        self.assertEqual(info["fusion_precision"], "bf16")
        self.assertFalse(info["rerank"])

    def test_legacy_edge_is_lazy_and_chopper_oom_uses_shortlist(self):
        import time

        import torch
        from src import rerank

        loader = self.chopper_fixture()
        for name in ("tokenizer.json", "onnx/model_quantized.onnx"):
            path = rerank.FOLDER / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        engine = api.Search("full")
        engine.search("special", "auto", 4)
        rerank.Reranker.assert_not_called()
        engine.search("special", "rerank", 4)
        rerank.Reranker.assert_called_once()
        candidates = engine.search("special", "candidates", 4)
        loader.return_value.score.side_effect = torch.cuda.OutOfMemoryError()
        adaptive = api.AdaptiveSearch(engine, 680)
        self.addCleanup(adaptive.close)
        self.assertEqual(
            adaptive.search("special", "auto", 4, None, time.perf_counter()),
            (candidates, True),
        )

    def test_chopper_startup_fallback_and_explicit_choice(self):
        import torch

        loader = self.chopper_fixture()
        loader.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertLogs("src.api", level="WARNING"):
            engine = api.Search("full")
        self.assertIsNone(engine.chopper)
        self.assertEqual(engine.fusion_precision, "int8")
        self.assertEqual(engine.search("special", "auto", 1), [self.key])
        with patch.dict("os.environ", {"MEMDEX_FUSION_RERANKER": "chopper"}):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                api.Search("full")
        loader.reset_mock()
        with patch.dict("os.environ", {"MEMDEX_FUSION_RERANKER": "edge"}):
            self.assertIsNone(api.Search("full").chopper)
        loader.assert_not_called()

    def test_cpu_all_keeps_edge_unless_explicitly_configured(self):
        import torch

        loader = self.chopper_fixture()
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "", "MEMDEX_CPU_ALL": "1"}):
            engine = api.Search("full")
            self.assertEqual(engine.fusion_precision, "int8")
            loader.assert_not_called()
            loader.return_value.engine.encoder.dtype = torch.float32
            with patch.dict("os.environ", {"MEMDEX_FUSION_RERANKER": "chopper"}):
                engine = api.Search("full")
            loader.assert_called_once_with("cpu")
            self.assertEqual(engine.fusion_precision, "fp32")

    def test_cpu_and_fusion_search_tags_favorites_images(self):
        self.build_search()
        for cpu in (True, False):
            env = {"CUDA_VISIBLE_DEVICES": "" if cpu else "0", "MEMDEX_CPU_ALL": "0"}
            with patch.dict("os.environ", env):
                engine = api.Search("full")
            modes = ["auto", "base", "rrf", "ocr", "desc", "bm25"]
            if not cpu:
                modes += ["candidates", "mistral", "rerank"]
            for mode in modes:
                with self.subTest(cpu=cpu, mode=mode):
                    self.assertEqual(engine.search("special", mode, 1), [self.key])
            for ids, _ in engine.vec.values():
                self.assertEqual(set(ids), set(engine.catalogue.items))
            for name, expected in {
                "ocr": [1, 0, 0],
                "desc": [0.6, 0, 0.8],
                "auto": [0.76, 0, 0.48],
            }.items():
                ids, matrix = engine.vec[name]
                np.testing.assert_allclose(matrix[ids.index(self.key), :3], expected)
            if not cpu:
                pos, matrix = engine.hybrid.index["nf_caption"]
                i = engine.hybrid.ids.index(self.key)
                np.testing.assert_allclose(matrix[pos == i, :3], [[0.6, 0, 0.8]])
        with patch.object(api.app.state, "search", engine, create=True):
            client = TestClient(api.app)
            info = client.get("/api/info").json()
            self.assertEqual(info["count"], 101)
            self.assertEqual(info["unique_count"], 102)
            self.assertEqual(info["final_counts"]["base"], 100)
            self.assertEqual(info["final_counts"]["memachh"], 1)
            self.assertEqual(info["base_excluded_count"], 1)
            tag = client.get("/api/tag?kind=audience&value=group").json()
            self.assertEqual(tag["total"], 100)
            for key in ["retired", "blocked", "alias"]:
                for route in ["/api/meme/", "/image/"]:
                    self.assertEqual(client.get(route + key).status_code, 404)
            item = client.get("/api/meme/" + self.key).json()
            self.assertIsNone(item["source_url"])
            self.assertNotIn(str(self.images), json.dumps(item))
            self.assertNotIn("source", item)
            self.assertEqual(client.get(item["image"]).content, self.image.read_bytes())
            self.image.write_bytes(b"replaced")
            self.assertEqual(client.get(item["image"]).status_code, 404)
