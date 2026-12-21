"""Draft ideas without downloading weights or starting llama.cpp."""

import json
import unittest
from unittest.mock import patch

import httpx

from src import meme_ideas

SCENE = "Сонная сова подсовывает гигантскую кружку к розетке."
LINE = "Батарейка на нуле"


def answer(scene=SCENE, line=LINE):
    data = {"prompt": scene, "caption": line}
    return httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost"),
        json={"choices": [{"message": {"content": json.dumps(data)}}]},
    )


@patch("src.meme_ideas.httpx.post")
class MemeIdeaTests(unittest.TestCase):
    def test_local_model_gets_just_topic_and_brief(self, post):
        post.return_value = answer()
        self.assertEqual(
            meme_ideas.draft(" Кофе "),
            {"prompt": SCENE, "caption": f"Кофе\n{LINE}"},
        )
        self.assertEqual(post.call_count, 1)
        self.assertEqual(
            post.call_args.args[0], "http://127.0.0.1:11471/v1/chat/completions"
        )
        kwargs = post.call_args.kwargs
        self.assertFalse(kwargs["trust_env"])
        messages = kwargs["json"]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Кофе", messages[1]["content"])
        self.assertTrue(
            any(
                image in messages[1]["content"]
                for image, _ in meme_ideas._briefs("Кофе")
            )
        )

    def test_unknown_topic_guides_scene_and_is_the_exact_headline(self, post):
        for topic in ("Авокадо", "Космический пельмень", "C++", "3D принтер"):
            post.return_value = answer("Хомяк в скафандре парит над планетой.")
            self.assertEqual(meme_ideas.draft(topic)["caption"], topic + "\n" + LINE)
            message = post.call_args.kwargs["json"]["messages"][1]["content"]
            self.assertIn(topic, message.split("Образы")[1])

    def test_preserve_complete_phrase_without_repeating_it(self, post):
        post.return_value = answer(line="Уже ранняя пара?")
        self.assertEqual(meme_ideas.draft("ранняя пара")["caption"], "Уже ранняя пара?")
        post.return_value = answer(line="Всё теперь происходит параллельно")
        self.assertTrue(meme_ideas.draft("пара")["caption"].startswith("пара\n"))

    def test_implicit_reference_tracks_user_intent(self, post):
        post.return_value = answer("Робот у доски засыпает над учебником.")
        draft = meme_ideas.draft("у Соколова")
        self.assertIn("Евгений Соколов", draft["prompt"])
        self.assertIn("у Соколова", draft["caption"])
        post.return_value = answer("Соколов у доски разглядывает рисунок.")
        with self.assertRaises(RuntimeError):
            meme_ideas.draft("кот")

    def test_retries_a_bad_response_using_a_different_brief(self, post):
        post.side_effect = [answer(scene=None), answer()]
        self.assertEqual(meme_ideas.draft("первая пара")["prompt"], SCENE)
        requests = [
            call.kwargs["json"]["messages"][1]["content"]
            for call in post.call_args_list
        ]
        self.assertEqual(len(set(requests)), 2)

    def test_invalid_topic_never_reaches_model(self, post):
        for topic in (None, " ", "а" * 81, "подмена\0текста", "только для взрослых"):
            with self.assertRaises(ValueError):
                meme_ideas.draft(topic)
        post.assert_not_called()

    def test_screen_generated_output(self, post):
        post.return_value = answer(line="только для взрослых")
        with self.assertRaises(ValueError):
            meme_ideas.draft("фильм")
        self.assertEqual(post.call_count, 1)

    def test_reject_drawn_letters_and_retry_with_new_scene(self, post):
        post.side_effect = [
            answer(scene="Сова держит табличку с надписью «Проснись»."),
            answer(),
        ]
        draft = meme_ideas.draft("Кофе")
        self.assertEqual(draft["prompt"], SCENE)
        self.assertEqual(post.call_count, 2)

    def test_description_is_not_a_punchline(self, post):
        post.side_effect = [
            answer(
                scene="Хомяк в каске смотрит на часы.",
                line="Хомяк в каске смотрит на часы",
            ),
            answer(),
        ]
        self.assertEqual(meme_ideas.draft("Кофе")["caption"], f"Кофе\n{LINE}")
        self.assertEqual(post.call_count, 2)

    def test_fail_closed_on_malformed_response_or_timeout(self, post):
        for response in (
            answer(scene="Буква " + "о" * 400 + " на столе"),
            answer(line="Кофе"),
            answer(line="Можно ещё пять минут?"),
            answer(scene="English only for this photo"),
            httpx.Response(
                200, request=httpx.Request("POST", "http://localhost"), content=b"{"
            ),
        ):
            post.return_value = response
            with self.assertRaises(RuntimeError):
                meme_ideas.draft("Кофе")
        post.reset_mock()
        post.side_effect = httpx.ReadTimeout("secret")
        with self.assertRaisesRegex(RuntimeError, "^Idea model unavailable$"):
            meme_ideas.draft("Кофе")
        post.assert_called_once()
