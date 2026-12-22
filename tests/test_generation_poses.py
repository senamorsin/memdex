"""Pose and camera instructions without a model server."""

import unittest
from unittest.mock import patch

from src import generation_poses as poses


@patch("src.local_llm.complete")
class PoseTests(unittest.TestCase):
    def test_free_text_uses_the_same_path_for_any_action_and_view(self, complete):
        for text, camera, action in (
            ("На корточках", "", "He squats low on his feet"),
            ("Лёжа на полу, ракурс сверху", "Overhead shot", "He lies on the floor"),
            ("Одна нога, руки вверх", "", "He balances on one foot with arms raised"),
            ("Сидит на качелях, вид сбоку", "Side view", "He sits on a swing"),
        ):
            complete.return_value = {"camera": camera, "pose": action}
            for scene, pose in (("Соколов в парке", text), ("Соколов " + text, "")):
                with self.subTest(scene=scene, pose=pose):
                    direction, full = poses.directions(scene, pose)
                    self.assertEqual(complete.call_args.args[1], pose or scene)
                    self.assertEqual(
                        direction, ". ".join(filter(None, (camera, action)))
                    )
                    self.assertTrue(full)

    def test_no_forced_pose_without_directions(self, complete):
        complete.return_value = {"camera": "", "pose": ""}
        self.assertEqual(poses.directions("Соколов на улице", ""), ("", False))
        self.assertEqual(poses.directions("Соколов в полный рост", ""), ("", True))

    def test_close_crops_and_pose_overrides(self, complete):
        complete.return_value = None
        for scene, pose in (
            ("В полный рост", "Крупным планом, в профиль"),
            ("Соколов по пояс", "Скрестил руки на груди"),
            ("Соколов не в полный рост", ""),
            ("Соколов", "Не в полный рост"),
        ):
            self.assertFalse(poses.directions(scene, pose)[1])
        self.assertTrue(poses.directions("Крупный план", "Стоит в полный рост")[1])

    def test_translated_close_up_does_not_trigger_a_wide_shot(self, complete):
        complete.return_value = {"camera": "Close-up", "pose": "He looks left."}
        self.assertEqual(
            poses.directions("Соколов в классе", "Лицо во весь кадр, смотрит влево"),
            ("Close-up. He looks left", False),
        )

    def test_unavailable_or_invalid_translation_keeps_original(self, complete):
        pose = "На корточках, руки в стороны"
        invalid = [
            RuntimeError("offline"),
            None,
            [],
            {},
            {"camera": "", "pose": 5},
            {"camera": "", "pose": "He " + "x" * 250},
            {"camera": "", "pose": "He sits.\nExplanation"},
            {"camera": "x" * 81, "pose": "He stands"},
        ]
        complete.side_effect = invalid
        for _ in invalid:
            self.assertEqual(poses.directions("Соколов у доски", pose), (pose, True))
        self.assertEqual(complete.call_count, len(invalid))
