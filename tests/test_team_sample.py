"""Verify team draws without loading the local archive or any real votes."""

import hashlib
import itertools
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from experiments.quality import team_sample as sample


class TeamSampleTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = self.dir / "team" / "manifest.json"
        self.enterContext(patch.object(sample, "MANIFEST", self.manifest))
        rng = random.Random(721)
        self.candidates = {
            f"{i:064x}": (self.dir / f"{i}.jpg", rng.getrandbits(64))
            for i in range(610)
        }
        self.pool = self.enterContext(
            patch.object(sample, "_eligible", return_value=("stamp", self.candidates))
        )

    @patch.object(sample, "_valid_jpeg", return_value=True)
    def test_draw_once(self, image):
        batch = sample.prepare()
        groups = [set(q) for q in batch["people"]]
        self.assertEqual(len(groups), 5)
        self.assertEqual(len(set.union(*groups)), 600)
        self.assertEqual(set.union(*groups), set(batch["files"]))
        common = set.intersection(*groups)
        self.assertEqual(len(common), 100)
        for a, b in itertools.combinations(groups, 2):
            self.assertEqual(a & b, common)
        for q in groups:
            self.assertEqual(len(q - common), 100)
        self.assertEqual(
            len({tuple(k for k in q if k in common) for q in batch["people"]}), 5
        )
        self.assertEqual(self.manifest.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.manifest.parent.stat().st_mode & 0o777, 0o700)
        original = self.manifest.read_bytes()
        with patch.object(sample, "_assign", side_effect=AssertionError):
            self.assertEqual(sample.prepare(), batch)
            self.assertEqual(image.call_count, 1200)
            image.return_value = False
            with self.assertRaises(ValueError):
                sample.prepare()
        self.assertEqual(self.manifest.read_bytes(), original)

    @patch.object(sample, "_valid_jpeg", return_value=True)
    def test_stale_screening_new_hold_and_path_change(self, _):
        batch = sample.prepare()
        self.pool.return_value = ("different", self.candidates)
        with self.assertRaises(ValueError):
            sample.load_manifest()
        self.pool.return_value = ("stamp", self.candidates)
        key = next(iter(batch["files"]))
        _, h = self.candidates.pop(key)
        with self.assertRaises(ValueError):
            sample.load_manifest()
        self.candidates[key] = (self.dir / "other.jpg", h)
        with self.assertRaises(ValueError):
            sample.load_manifest()

    @patch.object(sample, "_valid_jpeg", return_value=True)
    def test_bad_assignments_and_near_duplicate(self, _):
        batch = sample.prepare()
        people, files = batch["people"], batch["files"]
        second = people[1].copy()
        first_only = next(iter(set(people[0]) - set(second)))
        second[0] = first_only
        with self.assertRaises(ValueError):
            sample._validate([people[0], second, *people[2:]], files, self.candidates)
        with self.assertRaises(ValueError):
            sample._validate([people[0]] * 5, files, self.candidates)
        a, b = people[0][:2]
        self.candidates[b] = (self.candidates[b][0], self.candidates[a][1] ^ 0xFF)
        with self.assertRaises(ValueError):
            sample.load_manifest()

    def test_only_intact_plain_jpeg_bytes(self):
        path = self.dir / "image.jpg"
        picture = Image.new("RGB", (240, 240))
        picture.save(path)
        original = path.read_bytes()
        key = hashlib.sha256(original).hexdigest()
        self.assertTrue(sample._valid_jpeg(path, key))
        self.assertFalse(sample._valid_jpeg(path, "0" * 64))
        link = self.dir / "link.jpg"
        link.symlink_to(path)
        self.assertFalse(sample._valid_jpeg(link, key))
        path.write_bytes(original[:100] + b"\xff\xd9")
        self.assertFalse(sample._valid_jpeg(path, sample.digest(path)))
        picture.save(path, format="PNG")
        self.assertFalse(sample._valid_jpeg(path, sample.digest(path)))
        picture.save(path, comment=b"private")
        self.assertFalse(sample._valid_jpeg(path, sample.digest(path)))
        picture.resize((128, 128)).save(path)
        self.assertFalse(sample._valid_jpeg(path, sample.digest(path)))
