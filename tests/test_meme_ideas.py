"""Draft ideas without downloading weights or starting llama.cpp."""

import json
import unittest
from unittest.mock import patch

import httpx

from src import meme_ideas

SCENE = "Сонная сова подключает гигантскую кружку к розетке."
LINE = "До полной зарядки три чашки"
FIRST = {"prompt": SCENE, "caption": LINE}


def answer(scene=SCENE, line=LINE):
    data = {"замысел": "Кофе буквально заряжает.", "сцена": scene, "подпись": line}
    return httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost"),
        json={"choices": [{"message": {"content": json.dumps(data)}}]},
    )


def messages(call):
    system, user = call.kwargs["json"]["messages"]
    return system["content"], json.loads(user["content"])


@patch("src.local_llm.httpx.post")
class MemeIdeaTests(unittest.TestCase):
    def test_only_the_topic_is_supplied_for_both_known_and_novel_subjects(self, post):
        post.return_value = answer()
        for topic in ("Кофе", "дедлайн", "Космический пельмень", 'C++ и "ёж"'):
            with self.subTest(topic=topic):
                meme_ideas.draft(" " + topic + " ")
                system, data = messages(post.call_args)
                self.assertEqual(data, {"тема": topic})
                self.assertEqual(system, meme_ideas.SYSTEM_PROMPT)
        self.assertEqual(
            post.call_args.args[0], "http://127.0.0.1:11472/v1/chat/completions"
        )
        kwargs = post.call_args.kwargs
        self.assertFalse(kwargs["trust_env"])
        self.assertEqual(
            [m["role"] for m in kwargs["json"]["messages"]], ["system", "user"]
        )
        schema = kwargs["json"]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["замысел", "сцена", "подпись"])

    def test_existing_qwen_only_installation_uses_same_creative_request(self, post):
        post.side_effect = [httpx.ConnectError("refused"), answer()]
        self.assertEqual(meme_ideas.draft("Кофе"), FIRST)
        first, second = post.call_args_list
        self.assertEqual(second.args[0], "http://127.0.0.1:11471/v1/chat/completions")
        self.assertEqual(first.kwargs["json"], second.kwargs["json"])

    def test_model_owns_both_fields_including_line_breaks(self, post):
        for line in (LINE, "Перерыв окончен\nКофе ещё работает", "Уже можно включать?"):
            post.return_value = answer(line=line)
            self.assertEqual(
                meme_ideas.draft("Кофе"), {"prompt": SCENE, "caption": line}
            )
        self.assertEqual(post.call_count, 3)

    def test_new_variant_excludes_repeated_scene_or_caption(self, post):
        scene = "Бариста бережно ставит будильник под кофемашину."
        line = "Он тоже не проснулся"
        for duplicate in (
            answer(scene=scene, line=LINE.lower() + "!"),
            answer(scene=SCENE.replace("гигантскую", "большую"), line=line),
        ):
            post.reset_mock()
            post.side_effect = [duplicate, answer(scene, line)]
            result = meme_ideas.draft("Кофе", previous=FIRST)
            self.assertEqual(result, {"prompt": scene, "caption": line})
            self.assertEqual(post.call_count, 2)
            for call in post.call_args_list:
                _, data = messages(call)
                self.assertEqual(data["тема"], "Кофе")
                self.assertEqual(
                    data["предыдущий вариант"], {"сцена": SCENE, "подпись": LINE}
                )

    def test_reference_must_be_part_of_the_models_own_scene(self, post):
        scene = "Евгений Соколов в аудитории ставит будильник за парту."
        post.side_effect = [answer(), answer(scene, "Опять проспал")]
        draft = meme_ideas.draft("у Соколова")
        self.assertEqual(draft, {"prompt": scene, "caption": "Опять проспал"})
        self.assertEqual(post.call_count, 2)
        post.side_effect = [answer(scene), answer(line="У Соколова")]
        with self.assertRaises(RuntimeError):
            meme_ideas.draft("кот")

    def test_retries_a_bad_response_without_supplying_a_plot(self, post):
        post.side_effect = [answer(scene=None), answer()]
        self.assertEqual(meme_ideas.draft("Кофе"), FIRST)
        first, retry = map(messages, post.call_args_list)
        self.assertEqual(first[1], retry[1])
        self.assertNotEqual(first[0], retry[0])

    def test_invalid_topic_or_previous_idea_never_reaches_model(self, post):
        for topic in (None, " ", "а" * 81, "подмена\0текста", "только для взрослых"):
            with self.assertRaises(ValueError):
                meme_ideas.draft(topic)
        for previous in (
            [],
            {},
            {**FIRST, "reference": "abc"},
            {**FIRST, "prompt": 5},
            {**FIRST, "prompt": "только для взрослых"},
            {**FIRST, "caption": "а" * 201},
            {**FIRST, "prompt": "а" * 401},
            {**FIRST, "caption": "a\0b"},
        ):
            with self.assertRaises(ValueError):
                meme_ideas.draft("Кофе", previous=previous)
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
        self.assertEqual(meme_ideas.draft("Кофе"), FIRST)
        self.assertEqual(post.call_count, 2)

    def test_no_canned_fallback_on_bad_response_or_timeout(self, post):
        for response in (
            answer(scene="Буква " + "о" * 400 + " на столе"),
            answer(line="КОФЕ!"),
            answer(line=SCENE.rstrip(".")),
            answer(line="Верх\nСередина\nНиз"),
            answer(scene="Студент заoran в книгу и спит."),
            answer(scene="Sтудент уснул на парте."),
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
