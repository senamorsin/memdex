"""Draft ideas without downloading weights or starting llama.cpp."""

import json
import os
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


@patch.dict(os.environ, MEMDEX_LLM_SOCKET_DIR="")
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

    def test_variant_and_retry_keep_the_requested_action_in_the_scene(self, post):
        topic = "Чайник играет в хоккей"
        previous = {
            "prompt": "Чайник на коньках бьёт клюшкой по шайбе из сахара.",
            "caption": "Мне две шайбы, пожалуйста",
        }
        scene = (
            "Чайник с длинным носиком забивает шайбу, оставляя на льду след из пара."
        )
        line = "К третьему периоду закипел"
        post.side_effect = [answer(scene=None), answer(scene, line)]
        self.assertEqual(
            meme_ideas.draft(topic, previous=previous),
            {"prompt": scene, "caption": line},
        )
        self.assertEqual(post.call_count, 2)
        for system, data in map(messages, post.call_args_list):
            self.assertEqual(data["тема"], topic)
            self.assertNotIn(topic, system)
            self.assertIn("Если задано действие, покажи именно его", system)
            self.assertIn("узнаваемые черты", system)
            self.assertIn("неожиданный смысл конкретной детали кадра", system)
            self.assertIn("Действие меняй, только если тема его не задаёт", system)

    def test_reference_must_be_part_of_the_models_own_scene(self, post):
        scene = "Евгений Соколов в аудитории ставит будильник за парту."
        post.side_effect = [answer(), answer(scene, "Опять проспал")]
        draft = meme_ideas.draft("у Соколова")
        self.assertEqual(draft, {"prompt": scene, "caption": "Опять проспал"})
        self.assertEqual(post.call_count, 2)
        post.side_effect = [answer(scene), answer(line="У Соколова")]
        with self.assertRaises(RuntimeError):
            meme_ideas.draft("кот")

    def test_second_draft_restores_the_missing_action_and_keeps_the_subject(self, post):
        first = answer("Осьминог играет на восьми инструментах перед оркестром.")
        prompt = "Осьминог дирижировал оркестром, размахивая всеми восемью палочками."
        second = answer(prompt, "Кому тут мало одного дирижёра?")
        topic = "Осьминог дирижирует оркестром"
        post.side_effect = [first, second]
        self.assertEqual(meme_ideas.draft(topic)["prompt"], prompt)
        self.assertEqual(post.call_count, 2)
        _, request = messages(post.call_args)
        self.assertEqual(request["важные слова запроса"], ["дирижирует"])
        self.assertEqual(request["тема"], topic)
        post.reset_mock()
        post.side_effect = [second]
        self.assertEqual(meme_ideas.draft(topic)["prompt"], prompt)
        post.assert_called_once()

    def test_optional_revision_cannot_discard_a_valid_draft(self, post):
        topic = "Кот чинит самокат"
        prompt = "Кот разбирает маленький красный самокат."
        for revision in (
            answer(scene=None),
            answer("Мастер чинит огромный красный самокат."),
            answer("Кот разбирает зелёный самокат рядом с домом."),
            answer("Кот чинит самокат, только для взрослых."),
            httpx.ReadTimeout("offline"),
        ):
            post.reset_mock()
            post.side_effect = [answer(prompt), revision]
            self.assertEqual(meme_ideas.draft(topic)["prompt"], prompt)
            self.assertEqual(post.call_count, 2)

    def test_indirect_location_or_size_does_not_force_another_call(self, post):
        for topic, scene in (
            (
                "Кроссовки разных размеров",
                "На одной ноге огромный кроссовок, на другой крошечный.",
            ),
            ("Пингвин на пляже", "Пингвин в очках сидит на песке у моря."),
        ):
            post.reset_mock()
            post.return_value = answer(scene)
            self.assertEqual(meme_ideas.draft(topic)["prompt"], scene)
            post.assert_called_once()

    def test_comparison_requires_two_objects_even_when_the_noun_survives(self, post):
        examples = (
            (
                "Кроссовки разных размеров",
                "Крошечный человек сидит рядом с огромным кроссовком.",
                "Человек в крошечном кроссовке на левой ноге и огромном на правой.",
            ),
            (
                "Варежки разного цвета",
                "Красная варежка ползёт вверх по заснеженной горке.",
                "Одна варежка ярко-красная, другая изумрудно-зелёная.",
            ),
        )
        for topic, single, pair in examples:
            with self.subTest(topic=topic):
                post.reset_mock()
                post.side_effect = [answer(single), answer(pair)]
                self.assertEqual(meme_ideas.draft(topic)["prompt"], pair)
                self.assertEqual(post.call_count, 2)
                system, data = messages(post.call_args)
                self.assertIn("оба сравниваемых предмета", system)
                first, second = data["предметы для сравнения"]
                self.assertEqual(first, second)
                self.assertIn(first, {"кроссовок", "варежка"})
                self.assertEqual(data["важные слова запроса"], [topic.split(" ", 1)[1]])

    def test_comparison_recognizes_repeated_noun_or_reversed_word_order(self, post):
        first = "Гигантские кроссовки стоят рядом с маленькими тапочками."
        second = "Огромный кроссовок подпирает крошечный красный кроссовок."
        post.side_effect = [answer(first), answer(second)]
        result = meme_ideas.draft("Разного размера кроссовки")
        self.assertEqual(result["prompt"], second)
        _, request = messages(post.call_args)
        self.assertEqual(request["предметы для сравнения"], ["кроссовок"] * 2)

    def test_action_is_identified_without_prescribing_a_story(self, post):
        scene = "Хомяк несёт тяжёлый чемодан на вокзал."
        post.return_value = answer(scene)
        self.assertEqual(meme_ideas.draft("Хомяк несёт чемодан")["prompt"], scene)
        _, request = messages(post.call_args)
        self.assertEqual(request["действие из темы"], "несёт")
        self.assertNotIn("вокзал", str(request))

    def test_missing_object_is_restored_with_existing_context(self, post):
        first = "Продавец пытается догнать убегающую тележку."
        second = "Продавец пытается догнать тележку с кривым колесом."
        post.side_effect = [answer(first), answer(second)]
        result = meme_ideas.draft("Тележка с кривым колесом")
        self.assertEqual(result["prompt"], second)
        _, request = messages(post.call_args)
        self.assertEqual(request["черновик для правки"]["сцена"], first)
        self.assertEqual(request["важные слова запроса"], ["колесом"])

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
