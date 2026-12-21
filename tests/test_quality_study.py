"""Model and blind transfer tests use synthetic, disposable study files only."""

import hashlib
import importlib.util
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from experiments.quality.context import AXES, embed, labels, load_ratings, put, read
from experiments.quality_rating import create_app

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import adapt
    from experiments.quality import predict as cli
    from experiments.quality.expanded import choose as choose_expanded
    from experiments.quality.expanded_model import independent, source_model, whiten
    from experiments.quality.metrics import bootstrap, report, wilson
    from experiments.quality.model import (
        FOLDS,
        REPEATS,
        M,
        apply_head,
        balanced_rows,
        combine,
        head,
        linear,
        matrix,
        predict,
        splits,
    )
    from experiments.quality.results import compare_arms, pair_summary, portal
    from experiments.quality.train import choose


class Inputs(unittest.TestCase):
    def test_correct_alignment_or_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.savez(folder / "good.npz", ids=["z", "a", "x"], X=np.eye(3))
            self.assertTrue(
                np.array_equal(embed(folder, "good", ["a", "x"]), np.eye(3)[[1, 2]])
            )
            with self.assertRaises(KeyError):
                embed(folder, "good", ["missing"])
            np.savez(folder / "duplicate.npz", ids=["z", "z", "x"], X=np.eye(3))
            with self.assertRaises(ValueError):
                embed(folder, "duplicate", ["z"])

    def test_no_test_votes_before_seal(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("experiments.quality.context.FROZEN", Path(folder) / "none"),
            self.assertRaises(ValueError),
        ):
            load_ratings([], "test", Path(folder) / "empty.sqlite")

    def test_immutable_records(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.json"
            put(p, {"saved": 1}, lock=True)
            put(p, {"saved": 1}, lock=True)
            with self.assertRaises(ValueError):
                put(p, {"saved": 2}, lock=True)
            self.assertEqual(read(p)["saved"], 1)

    def test_missing_is_not_a_negative(self):
        self.assertEqual(
            labels([dict(zip(AXES, [0, None, None], strict=True))]).tolist(),
            [[0, -1, -1]],
        )


@unittest.skipUnless(
    MODELLING, "Run with bash experiments/quality/python.sh for modelling tests"
)
class LearningTests(unittest.TestCase):
    def test_paired_ratings_require_two_answers(self):
        pairs = [(None, None), (1, None), (0, 1), (1, 0), (0, 0), (0, 1)]
        counts = pair_summary([{"funny": a, "current": b} for a, b in pairs])
        self.assertEqual(
            counts, {"both": 0, "funny_only": 1, "current_only": 2, "neither": 1}
        )

    def test_balanced_pseudo_labels(self):
        x = np.ones((10, 2))
        y = np.array([0] * 7 + [1] * 3)
        weak = {
            "X": np.zeros((20, 2)),
            "source": np.array(["nish_memes"] * 3 + ["dead_cat_part1"] * 17),
        }
        _, all_y, w = balanced_rows(x, y, weak, "weak_mix")
        np.testing.assert_allclose([w[all_y == 0].sum(), w[all_y == 1].sum()], [5, 5])
        np.testing.assert_allclose([w[10:13].sum(), w[13:].sum()], [0.625, 0.625])
        with self.assertRaises(ValueError):
            head("weak_mix", 1, {M: x}, np.column_stack([y] * 3), weak)

    def test_fold_independence(self):
        groups = np.array([(0, 0, 0), (0, 1, 0), (1, 1, 1)] * 20)
        pairs = splits(groups)
        self.assertEqual(len(pairs), FOLDS * REPEATS)
        for train, test in pairs:
            self.assertFalse(set(train) & set(test))
            self.assertEqual(set(train) | set(test), set(range(len(groups))))
        self.assertTrue(
            (np.bincount(np.hstack([b for a, b in pairs])) == REPEATS).all()
        )

    def test_saved_multi_input_predictor(self):
        rng = np.random.default_rng(42)
        x = {M: rng.normal(size=(50, 7)), "bge_ocr": rng.normal(size=(50, 6))}
        y = rng.integers(0, 2, size=(50, 3))
        y[0, 1] = -1
        data = {M: x[M].copy(), "bge_ocr": x["bge_ocr"].copy()}
        params = [
            head(name, i, data, y, None) for i, name in enumerate([M, "image_text", M])
        ]
        merged = matrix("image_text", x)
        w, b = linear(merged[1:], y[1:, 1], None, "image_text")
        score = predict(params, data, "min_axes")
        np.testing.assert_allclose(merged @ w + b, score[:, 1])
        np.testing.assert_allclose(score[:, 2], np.minimum(score[:, 0], score[:, 1]))
        np.testing.assert_allclose(apply_head(params[0], x), score[:, 0])
        with self.assertRaises(ValueError):
            combine(None, None, None, "unknown")

    def test_perfect_and_tied_metrics(self):
        y = np.array([1, 0, 1, 0, -1])
        r = report(y, np.array([2, -1, 1, -1, 98]), intervals=True)
        for k in ("accuracy", "auc", "ap", "balanced_accuracy"):
            self.assertEqual(r[k], 1)
        self.assertEqual(r["n"], 4)
        self.assertEqual(r["ci95"]["auc"], [1, 1])
        tied = bootstrap(y[:-1], np.zeros(4))
        for k in ("auc", "ap", "balanced_accuracy"):
            self.assertEqual(tied[k], [0.5, 0.5])
        self.assertIsNone(wilson(0, 0))
        self.assertEqual(report(np.array([-1]), np.array([0.42])), {"n": 0})
        self.assertNotIn("auc", report(np.array([1, 1]), np.zeros(2)))

    def test_challenger_guard(self):
        for d, r, n, winner in [
            (0.001, 10, True, "simple"),
            (0.08, 6, True, "simple"),
            (0.08, 9, False, "simple"),
            (0.08, 7, True, "variant"),
        ]:
            scores = {"variant": {"delta": d, "better_repeats": r, "utility": 0.8}}
            self.assertEqual(choose(scores, ["variant"] if n else [], "simple"), winner)


@unittest.skipUnless(MODELLING, "Prediction requires optional modelling packages")
class LocalPredictor(unittest.TestCase):
    def test_domain_and_strict_thresholds(self):
        row = {"ocr_raw": "Ещё пять минут", "ocr_status": "ok", "ocr_confidence": 0.89}
        self.assertEqual(cli.domain(row), "ru_text")
        for update, expected in [
            ({"ocr_status": "no_text"}, "no_text"),
            ({"ocr_confidence": 0.888}, "low_ocr"),
            ({"ocr_confidence": float("nan")}, "low_ocr"),
            ({"language": "en"}, "other_language"),
            ({"ocr_raw": "Луна"}, "other_language"),
            ({"ocr_raw": "English caption, только"}, "other_language"),
        ]:
            self.assertEqual(cli.domain({**row, **update}), expected)

    def test_score_excluded_if_unreliable_or_withheld(self):
        x = [0, -0.5, -0.5]
        gate = {
            "adult": None,
            "adult_evidence": None,
            "review": None,
            "visible": True,
            "sha256": "test",
        }
        ranks = {k: np.array([-1, 0, 0.1, 0.2]) for k in AXES}
        result = cli.describe(x, "ru_text", gate, ranks)["experimental_quality"]
        self.assertEqual(result["funny"]["rank_percentile"], 25)
        self.assertTrue(result["funny"]["prediction"])
        self.assertFalse(result["both"]["prediction"])
        for change in (
            {"adult": True},
            {"adult_evidence": ["term"]},
            {"visible": False},
            {"review": ["missing"]},
        ):
            row = cli.describe(x, "ru_text", {**gate, **change}, ranks)
            self.assertIsNone(row["experimental_quality"])
            self.assertNotEqual(row["content"], "visible")
        self.assertIsNone(
            cli.describe(x, "no_text", gate, ranks)["experimental_quality"]
        )
        with self.assertRaises(ValueError):
            cli.describe([1, np.nan, 0], "ru_text", gate, ranks)

    def test_supported_files_and_duplicate_identity(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        img = Image.new("RGB", (36, 44), color="blue")
        paths = []
        for kind in ("png", "jpg", "webp"):
            p = folder / ("example." + kind)
            img.save(p)
            paths.append(p)
        duplicate = folder / "duplicate.jpg"
        duplicate.write_bytes(paths[1].read_bytes())
        self.assertEqual(len(cli.prepare([*paths, duplicate])), 3)
        link = folder / "link"
        link.symlink_to(paths[0])
        img.save(folder / "bad.bmp")
        for invalid in [link, folder / "missing", folder / "bad.bmp"]:
            with self.assertRaises(ValueError):
                cli.prepare([invalid])

    def test_refresh_cannot_reopen_a_withheld_catalogue_item(self):
        row = {"sha256": "k", "id": "k", "image_path": "private/file.png"}
        cached = {
            "content": "review",
            "domain": "ru_text",
            "experimental_quality": None,
        }
        stats = {"comparison_pool": 1, "frozen": "x", "scoring_hash": "x"}
        with (
            patch.object(cli, "verify_freeze", return_value={}),
            patch.object(cli, "prepare", return_value={"k": row}),
            patch.object(cli, "read", side_effect=[stats, ["k"]]),
            patch.object(cli, "digest", return_value="x"),
            patch.object(cli, "load", return_value={"k": dict.fromkeys(AXES, 1)}),
            patch.object(cli, "cached", return_value={"k": cached}),
            patch.object(cli, "fresh") as fresh,
        ):
            self.assertEqual(
                cli.run([], refresh=True), [{"file": "file.png", **cached}]
            )
            fresh.assert_not_called()


@unittest.skipUnless(MODELLING, "Weak supervision uses optional modelling packages")
class ExtraSources(unittest.TestCase):
    def test_components_and_study_roles(self):
        row = {
            "id": "a",
            "image_path": "example.jpg",
            "sha256": "a",
            "sources": ["memachh"],
            "status": "ok",
            "component": "A",
            "study_roles": [],
            "archive_group": False,
            "cross_source": False,
            "width": 320,
            "height": 250,
        }
        cases = [
            {},
            {"study_roles": ["train"]},
            {"study_roles": ["test"]},
            {"archive_group": True},
            {"cross_source": True},
            {"height": 100},
            {"study_roles": ["weak"]},
        ]
        rows = [
            {**row, "id": str(i), "component": str(i), **s} for i, s in enumerate(cases)
        ]
        selected = list(choose_expanded([*rows, rows[0]]))
        self.assertCountEqual([r["id"] for r in selected], ["0", "6"])

    def test_exclude_neighbors_across_blocks_and_modalities(self):
        vec = np.eye(7)
        views = {"image": vec[[0, 1, 1, 2, 3, 4]], "text": vec[[0, 1, 2, 2, 1, 4]]}
        references = {"image": vec[[0]], "text": vec[[4]]}
        limits = {"image": 0.9, "text": 0.94}
        for size in (1, 2, 3, 10):
            keep, report = independent(views, references, limits, block=size)
            self.assertEqual(keep.tolist(), [False, True, False, True, False, False])
            self.assertEqual(report["study_total"], 2)
            self.assertEqual(report["internal"], 2)

    def test_source_features_do_not_require_humor_labels(self):
        x = np.eye(3)[[0, 0, 1, 2, 2, 2]]
        src = np.array(["memachh"] * 2 + ["nish_memes"] + ["dead_cat_part1"] * 3)
        model = source_model(x, src)
        self.assertEqual(model.predict(x).tolist(), [0, 0, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            source_model(x[:3], src[:3])
        rng = np.random.default_rng(42)
        a = rng.normal(size=(8, 20))
        b = rng.normal(size=(12, 20))
        clean = whiten(a, b)
        np.testing.assert_allclose(np.linalg.norm(clean, axis=1), 1)
        np.testing.assert_allclose(whiten(a[:2], b), clean[:2])


@unittest.skipUnless(MODELLING, "Pair comparison needs the modelling environment")
class Adaptation(unittest.TestCase):
    def test_pair_exclusion_and_ties(self):
        y = np.tile([[1, 1, 1], [0, 0, 0]], (5, 1))
        groups = np.repeat(["top", "random"], 4)
        # Two pilot rows, then eight catalogue rows. An identity block makes
        # the two omitted feature rows directly observable in every fit.
        data = {field: np.eye(len(y)) for field in (adapt.M, adapt.R)}
        seen = []

        def fake_fit(x, target, weak, field):
            ids = x.argmax(axis=1)
            np.testing.assert_array_equal(target, y[ids, 0])
            seen.append(tuple(ids))
            return np.zeros(x.shape[1]), 0

        with patch.object(adapt, "linear", side_effect=fake_fit):
            stats = adapt.paired(data, y, groups, y[2:].astype(float))
        self.assertEqual(stats["pairs"]["all"]["both"], 16)
        self.assertEqual(stats["pairs"]["random"]["both"], 4)
        self.assertEqual(stats["auc"]["v1"]["all"]["both"], 1.0)
        self.assertEqual(stats["auc"]["pooled"]["all"]["both"], 0.5)
        self.assertEqual(seen[:2], [(0, 1), (0, 1)])
        expected = []
        for i in range(2, 10):
            for j in range(i + 1, 10):
                if y[i, 0] == y[j, 0]:
                    continue
                keep = tuple(k for k in range(2, 10) if k not in (i, j))
                expected.extend([keep] * 2 + [(0, 1, *keep)] * 6)
        self.assertEqual(seen[2:], expected)

    def test_cached_scores_use_adapted_model_only_on_visible_images(self):
        import pyarrow as pa

        archive = {k: {"sha256": k, **dict.fromkeys(AXES, -99)} for k in ("ok", "held")}
        gates = pa.Table.from_pylist(
            [
                {
                    "id": k,
                    "sha256": k,
                    "visible": k == "ok",
                    "adult": None,
                    "adult_evidence": [],
                    "review": [] if k == "ok" else ["review"],
                }
                for k in archive
            ]
        )
        source = pa.Table.from_pylist([{"id": k} for k in archive])
        params = [{"bias": np.array(0), M: np.array([a])} for a in (2, 1, 10)]
        with (
            patch.object(cli, "screened", return_value={"ok": "ok"}),
            patch.object(cli.pq, "read_table", side_effect=[gates, source]),
            patch.object(cli, "domain", return_value="ru_text"),
            patch.object(cli, "indexed", return_value=np.array([[1.0]])) as vectors,
        ):
            out = cli.cached(
                archive, archive, {axis: np.array([0.0]) for axis in AXES}, params
            )
        vectors.assert_called_once_with(M, ["ok"])
        self.assertIsNone(out["held"]["experimental_quality"])
        self.assertEqual(out["ok"]["experimental_quality"]["both"]["margin"], 1.0)


class BlindStudy(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.images.mkdir()
        self.manifest = self.root / "trial.json"
        self.db = self.root / "study.db"
        self.ids = []
        self.items = []
        for i in range(5):
            name = f"{i}.jpg"
            data = b"private test bytes " + str(i).encode()
            (self.images / name).write_bytes(data)
            key = hashlib.sha256(data).hexdigest()
            self.ids.append(key)
            self.items.append({"id": key, "filename": name, "split": "transfer"})
        put(self.manifest, {"version": 1, "items": self.items[:4]})
        self.arms = {
            k: {"arm": "top" if i in (0, 2) else "random"}
            for i, k in enumerate(self.ids[:4])
        }
        self.headers = {"X-Memdex": "rating"}

    def client(self):
        app = create_app(self.manifest, self.images, self.db, blind=True)
        return TestClient(app)

    def vote(self, client, index, answer, revision=0, status=200):
        res = client.post(
            "/api/rate",
            json={"id": self.ids[index], "answer": answer, "revision": revision},
            headers=self.headers,
        )
        self.assertEqual(res.status_code, status)

    def test_finalization_guards(self):
        with self.client() as c:
            rev = dict.fromkeys(self.ids[:4], 1)
            self.assertEqual(c.post("/api/finalize", json=rev).status_code, 403)
            self.assertEqual(
                c.post("/api/finalize", json=rev, headers=self.headers).status_code, 409
            )
            for i, answer in enumerate(
                ["fun_current", "flat_current", "fun_unsure", "skip"]
            ):
                self.vote(c, i, answer)
            self.vote(c, 0, "fun_old", 1)
            self.assertEqual(
                c.post("/api/finalize", json=rev, headers=self.headers).status_code, 409
            )
            rev[self.ids[0]] = 2
            self.assertTrue(
                c.post("/api/finalize", json=rev, headers=self.headers).json()["locked"]
            )
            self.vote(c, 0, "fun_current", 2, 409)
            self.vote(c, 0, "flag", 2)
            self.assertEqual(c.get("/image/" + self.ids[0]).status_code, 404)
        with self.client() as c:
            self.assertTrue(c.get("/api/state").json()["locked"])
            self.assertTrue(
                c.post("/api/finalize", json=rev, headers=self.headers).json()["locked"]
            )
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM locked_studies").fetchone()[0], 1
            )

    @unittest.skipUnless(MODELLING, "Report tests require optional modelling packages")
    def test_report_and_gallery_access(self):
        gallery = self.ids[-1]
        paths = {gallery: self.images / "4.jpg"}
        args = (
            self.manifest,
            self.images,
            self.db,
            self.arms,
            {"archive": {"total": 5}},
            [{"id": gallery}],
        )
        with self.assertRaises(ValueError):
            portal(*args, {self.ids[0]: self.images / "0.jpg"})
        with TestClient(portal(*args, paths)) as client:
            info = client.get("/api/report").json()
            self.assertNotIn("stats", info["transfer"])
            self.assertNotIn(self.ids[0], str(info))
            self.assertEqual(client.get("/example/" + self.ids[0]).status_code, 404)
            self.assertEqual(client.get("/image/" + gallery).status_code, 404)
            self.assertEqual(client.get("/example/" + gallery).status_code, 200)
            self.assertEqual(client.get("/transfer_private.json").status_code, 404)
            paper = self.root / "numbers.pdf"
            with patch("experiments.quality.results.PAPER", paper):
                self.assertEqual(client.get("/report.pdf").status_code, 404)
                self.assertFalse(client.get("/api/report").json()["paper"])
                paper.write_bytes(b"aggregate figures")
                self.assertTrue(client.get("/api/report").json()["paper"])
                self.assertEqual(
                    client.get("/report.pdf").content, b"aggregate figures"
                )
                paper.unlink()
                paper.symlink_to(self.manifest)
                self.assertEqual(client.get("/report.pdf").status_code, 404)
            self.assertEqual(client.post("/api/hide/" + gallery).status_code, 403)
            (self.images / "4.jpg").write_bytes(b"changed source")
            self.assertEqual(client.get("/example/" + gallery).status_code, 404)
            (self.images / "4.jpg").write_bytes(b"private test bytes 4")
            self.assertEqual(
                client.post("/api/hide/" + gallery, headers=self.headers).status_code,
                200,
            )
            self.assertEqual(client.get("/example/" + gallery).status_code, 404)
            self.assertFalse(client.get("/api/report").json()["cards"])
            for i, answer in enumerate(
                ["fun_current", "flat_current", "fun_unsure", "skip"]
            ):
                self.vote(client, i, answer)
            self.assertNotIn("stats", client.get("/api/report").json()["transfer"])
            client.post(
                "/api/finalize",
                json=dict.fromkeys(self.ids[:4], 1),
                headers=self.headers,
            ).raise_for_status()
            output = client.get("/api/report").json()["transfer"]["stats"]
            self.assertEqual(output["both"]["top"]["valid"], 1)
            self.assertEqual(output["both"]["difference"], 1)
            lo, hi = output["both"]["difference_ci95"]
            self.assertAlmostEqual(lo, 1 - np.sqrt(2) * (1 - 0.2065493144))
            self.assertAlmostEqual(hi, 1)
            self.assertEqual(output["funny"]["top"]["valid"], 2)
            self.assertEqual(output["funny"]["random"]["valid"], 1)
            self.assertEqual(output["current"]["difference"], 0)

    @unittest.skipUnless(MODELLING, "Report tests require optional modelling packages")
    def test_empty_control(self):
        missing = compare_arms(
            self.arms, [{"id": k, "funny": None, "current": None} for k in self.arms]
        )
        self.assertIsNone(missing["both"]["top"]["rate"])
        self.assertNotIn("difference", missing["both"])
        self.assertNotIn("difference_ci95", missing["both"])

    @unittest.skipUnless(MODELLING, "Report tests require optional modelling packages")
    def test_confirmed_aggregate_only(self):
        from experiments.quality import report as paper

        trial = {"arms": self.arms, "model": "frozen"}
        put(self.root / "transfer_protocol.json", {"n": 4, "arm": 2, "model": "frozen"})
        output = self.root / "transfer_results.json"
        with (
            self.client() as c,
            patch.multiple(
                paper, CONTROL=self.manifest, DATABASE=self.db, OUT=self.root
            ),
            patch(
                "experiments.quality.results.verify_release", return_value=trial
            ) as check,
        ):
            for i, value in enumerate(
                ["fun_current", "fun_old", "flat_old", "fun_unsure"]
            ):
                self.vote(c, i, value)
            self.assertIsNone(paper.confirmed_transfer())
            check.assert_not_called()
            self.assertFalse(output.exists())
            c.post(
                "/api/finalize",
                json=dict.fromkeys(self.ids[:4], 1),
                headers=self.headers,
            ).raise_for_status()
            stats = paper.confirmed_transfer()
            self.assertEqual(stats["both"]["difference"], 0.5)
            self.assertEqual(stats["both"]["random"]["valid"], 1)
            self.assertEqual(read(output)["stats"], stats)
            self.assertTrue(all(k not in output.read_text() for k in self.ids))
            self.vote(c, 0, "flag", 1)
            self.assertEqual(paper.confirmed_transfer(), stats)
