"""Small deterministic catalogues for profile construction, ranking and exclusion."""

import unittest

import numpy as np

from src.personalization import Personalizer, _ranks, exact_search


def catalogue(axes, *, hidden=(), aliases=None, topics=None):
    labels = topics or {}
    return Personalizer(
        list(axes),
        np.array(list(axes.values()), dtype=np.float32),
        {k: {"topics": labels.get(k)} for k in axes if k not in hidden},
        aliases,
    )


class Personalization(unittest.TestCase):
    def test_exact_modes_and_quoted_phrases(self):
        for mode in ("rrf", "ocr", "bm25"):
            self.assertTrue(exact_search("без кавычек", mode))
        for query in (
            '"кот"',
            "«все сюда»",
            "‘я здесь’",
            "найди „пёс“",
            "“где я”",
            "'я'",
        ):
            self.assertTrue(exact_search(query, "auto"))
        self.assertFalse(exact_search("разбудите кота", "desc"))

    def test_age_decay_or_position_for_the_entire_mixed_history(self):
        axes = {str(i): [1, i] for i in range(61)}
        model = catalogue(axes)
        now = 200 * 86400
        times = {key: now - int(key) * 86400 for key in axes}
        profile = model.profile(axes, times, now=now)
        np.testing.assert_allclose(profile.weights[[0, 30, 60]], [1, 0.6, 0.4])
        times.pop("1")
        profile = model.profile(axes, times, now=now)
        np.testing.assert_allclose(profile.weights[[0, 30, 60]], [1, 0.5, 0.25])
        baseline = model.profile(axes, times, baseline=True)
        np.testing.assert_allclose(baseline.weights, 1)
        self.assertAlmostEqual(float(np.linalg.norm(profile.vector)), 1.0, places=5)

    def test_all_saved_removed_before_the_200_limit_and_before_mmr(self):
        saved = ["s" + str(i) for i in range(215)]
        axes = {k: [1, 0] for k in saved + ["hidden", "outside", "other"]}
        axes["invalid"] = [0, 0]
        model = catalogue(axes, hidden=["hidden"], aliases={"retired": saved[0]})
        profile = model.profile(["retired", "hidden", "unknown", "invalid", *saved])
        self.assertEqual(profile.used, 200)
        self.assertEqual(profile.ids, tuple(saved[:200]))
        self.assertEqual(profile.excluded, {*saved, "invalid"})
        self.assertEqual(model.feed(profile), ["outside", "other"])
        candidates = ["retired", *axes, "outside"]
        self.assertEqual(model.discover(candidates, profile), ["outside", "other"])
        self.assertEqual(
            model.feed(profile, allowed={"hidden", "retired", "other"}), ["other"]
        )

    def test_unavailable_or_cancelled_profiles_fall_back(self):
        model = catalogue({"x": [1, 0], "y": [-1, 0], "z": [0, 1], "bad": [np.nan, 1]})
        for profile in (
            model.profile([]),
            model.profile(["bad", "x", "y"], baseline=True),
        ):
            self.assertIsNone(profile.vector)
            self.assertEqual(model.personal(["z", "x"], profile), ["z", "x"])
            self.assertEqual(model.feed(profile), [])
        profile = model.profile(["x"])
        self.assertEqual(model.feed(profile, allowed=set()), [])
        self.assertEqual(model.feed(profile, allowed={"bad"}), [])
        self.assertEqual(model.personal(["bad", "z", "y"], profile), ["bad", "z", "y"])

    def test_rank_ties_and_profile_boundaries(self):
        self.assertIsNone(_ranks([5, 5]))
        np.testing.assert_allclose(_ranks([2, 1, 1, 3]), [2 / 3, 1 / 6, 1 / 6, 1])
        ids = [str(i) for i in range(25)]
        axes = {k: [0, 1] for k in ids}
        axes.update({"0": [-1, 0], "1": [1, 0], "23": [1, 0]})
        saved = ["s" + str(i) for i in range(120)]
        axes.update({key: [1, 0] for key in saved})
        model = catalogue(axes)
        profile = model.profile(saved)
        self.assertEqual(model.personal(ids, profile, weight=0), ids)
        self.assertEqual(model.personal(ids, model.profile(saved[:1])), ids)
        result = model.personal(ids, profile)
        self.assertEqual(result[0], "1")
        self.assertEqual(result[20:], ids[20:])
        self.assertEqual(set(result), set(ids))
        self.assertEqual(model.personal(ids, profile, keep_first=True)[0], "0")
        self.assertEqual(model.personal(["0"], profile), ["0"])

    def test_category_bonus_is_smoothed_and_returns_unused_weight(self):
        axes = {str(i): [1, 0] for i in range(21)}
        # A rare topic, a common label and one untagged result.
        model = catalogue(
            axes,
            topics={
                "0": ["rare", "all"],
                "1": ["rare"],
                "2": ["all"],
                **{str(i): ["all"] for i in range(3, 20)},
            },
        )
        profile = model.profile(["0"])
        np.testing.assert_allclose(
            model._category_ranks(["0", "1", "2", "20"], profile), [2 / 3, 1, 1 / 3, 0]
        )
        self.assertIsNone(model._category_ranks(["2", "3"], profile))
        self.assertEqual(
            model.personal(["2", "3"], profile, categories=True), ["2", "3"]
        )

    def test_discovery_lowers_repetition_and_preserves_a_control(self):
        ids = [str(i) for i in range(20)]
        axes = {key: [1, 0] for key in ids}
        axes["3"] = [-1, 0]
        model = catalogue(axes)
        profile = model.profile(["1"])
        eligible = ["0", *ids[2:]]
        self.assertEqual(model.discover(ids, profile, diversity=1), eligible)
        varied = model.discover(ids, profile)
        self.assertEqual(varied[:2], ["0", "3"])
        self.assertCountEqual(varied, eligible)

    def test_mmr_matches_greedy_definition_after_all_exclusions(self):
        rng = np.random.default_rng(42)
        axes = {str(i): rng.normal(size=16) for i in range(330)}
        model = catalogue(axes, aliases={"legacy": "219"})
        profile = model.profile(list(axes)[:220])
        candidates = ["legacy", "210", "220", "5", *list(axes)[220:300], "hidden"]
        eligible = list(axes)[220:300]
        units = model._units(eligible)
        relevance = np.linspace(1, 0, len(units))
        for weight in (0, 0.7, 0.8, 0.9, 1):
            with self.subTest(weight=weight):
                chosen = [0]
                remaining = list(range(1, len(units)))
                while remaining:
                    overlap = (units[remaining] @ units[chosen].T).max(axis=1)
                    scores = (
                        weight * relevance[remaining] - (1 - weight) * (1 + overlap) / 2
                    )
                    chosen.append(remaining.pop(int(np.argmax(scores))))
                actual = model.discover(candidates, profile, diversity=weight)
                self.assertEqual(actual, [eligible[i] for i in chosen])
                if weight == 1:
                    self.assertEqual(actual, eligible)

    def test_optional_near_copy_check_requires_a_specific_saved_match(self):
        axes = {str(i): [1, 0] for i in range(20)}
        axes.update({"1": [0, 1], "2": [0, -1], "saved": [0, 1]})
        model = catalogue(axes)
        profile = model.profile(["saved"])
        ids = list(axes)[:-1]
        self.assertEqual(model.discover(ids, profile)[:2], ["0", "1"])
        self.assertEqual(
            model.discover(ids, profile, copy_threshold=0.99)[:2], ["0", "2"]
        )
        self.assertEqual(model.discover(ids, profile, copy_threshold=1)[:2], ["0", "1"])
        self.assertEqual(
            model.discover(ids, profile, diversity=1, copy_threshold=0.99), ids
        )

    def test_feed_compares_all_available_memes_then_diversifies(self):
        axes = {str(i): [1, 0] for i in range(150)}
        axes.update({"a": [0, 1], "b": [0, 0.5], "c": [0, 5], "d": [0.3, 0.7]})
        model = catalogue(axes)
        profile = model.profile(["a"])
        self.assertEqual(model.feed(profile, k=2, diversity=1), ["b", "c"])
        self.assertEqual(model.feed(profile, k=2, diversity=0), ["b", "0"])
        self.assertEqual(model.feed(profile, k=2, allowed={"c", "d", "a"}), ["c", "d"])
        self.assertEqual(model.feed(profile, k=1), ["b"])

    def test_multiple_interests_are_deterministic(self):
        model = catalogue(
            {"x": [1, 0], "y": [0, 1], "z": [1, 1], "xx": [1, 0], "yy": [0, 1]}
        )
        profile = model.profile(["x", "y"])
        self.assertEqual(model.feed(profile, k=1), ["z"])
        for _ in range(3):
            self.assertEqual(model.feed(profile, k=2, centers=2), ["xx", "yy"])
