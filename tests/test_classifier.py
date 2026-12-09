import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import classifier, gemini, prompts
from src.classifier import affection_classifier, build_input, build_questions, parse_score


def fake_decisions_client(*side_effect):
    create = AsyncMock(side_effect=list(side_effect))
    return (
        SimpleNamespace(aio=SimpleNamespace(decisions=SimpleNamespace(create=create))),
        create,
    )


def score_answer(score=3.0, probabilities=None, confidence=0.9):
    answer = SimpleNamespace(
        type="score",
        score=score,
        probabilities=probabilities,
        confidence=confidence,
    )
    return SimpleNamespace(answers={"affection": answer})


class ParseScoreTests(unittest.TestCase):
    def test_expected_score_from_probabilities_sdk_object(self):
        # Level 3 is neutral (0), level 4 is polite (+2).
        neutral = score_answer(score=3.02, probabilities={"2": 0.02, "3": 0.94, "4": 0.04})
        self.assertEqual(0, parse_score(neutral))

        polite = score_answer(score=4.0, probabilities={"3": 0.10, "4": 0.80, "5": 0.10})
        self.assertEqual(2, parse_score(polite))

        mildly_polite = score_answer(score=3.5, probabilities={"3": 0.50, "4": 0.50})
        self.assertEqual(1, parse_score(mildly_polite))

        compliment = score_answer(score=5.0, probabilities={"4": 0.15, "5": 0.75, "6": 0.10})
        self.assertEqual(5, parse_score(compliment))

        heartfelt = score_answer(score=5.9, probabilities={"5": 0.10, "6": 0.90})
        self.assertEqual(10, parse_score(heartfelt))

        rude = score_answer(score=2.0, probabilities={"1": 0.10, "2": 0.80, "3": 0.10})
        self.assertEqual(-2, parse_score(rude))

        insult = score_answer(score=1.0, probabilities={"0": 0.10, "1": 0.75, "2": 0.15})
        self.assertEqual(-5, parse_score(insult))

        abusive = score_answer(score=0.1, probabilities={"0": 0.90, "1": 0.10})
        self.assertEqual(-10, parse_score(abusive))

    def test_expected_score_from_plain_dict_and_unnormalized_probabilities(self):
        raw = {
            "answers": {
                "affection": {
                    "type": "score",
                    "score": 4.0,
                    "probabilities": {3: 0.1, 4: 0.7},  # sums to 0.8 -> 0.875 * 2 = 1.75 -> 2
                }
            }
        }
        self.assertEqual(2, parse_score(raw))

    def test_falls_back_to_scalar_score_when_probabilities_missing_or_empty(self):
        self.assertEqual(0, parse_score(score_answer(score=3.0, probabilities=None)))
        self.assertEqual(2, parse_score(score_answer(score=4.0, probabilities={})))
        # Halfway between level 4 (+2) and level 5 (+5) is 3.5 -> rounds to 4.
        self.assertEqual(4, parse_score(score_answer(score=4.5, probabilities=None)))
        # Halfway between level 2 (-2) and level 3 (0) is -1.0.
        self.assertEqual(-1, parse_score(score_answer(score=2.5, probabilities=None)))

    def test_clamps_out_of_range_scalar_score(self):
        self.assertEqual(-10, parse_score(score_answer(score=-5.0, probabilities=None)))
        self.assertEqual(10, parse_score(score_answer(score=99.0, probabilities=None)))

    def test_invalid_or_missing_results_return_none(self):
        bad_results = [
            None,
            {},
            SimpleNamespace(answers={}),
            {"answers": {"affection": {}}},
            {"answers": {"affection": {"score": "high"}}},
            {"answers": {"affection": {"score": math.nan}}},
            {"answers": {"affection": {"score": math.inf}}},
            {"answers": {"affection": {"score": True}}},
            {"answers": {"affection": {"probabilities": "bad"}}},
            {"answers": {"affection": {"probabilities": {"0": "bad"}}}},
            {"answers": {"affection": {"probabilities": {"0": -0.5, "3": 1.5}}}},
            {"answers": {"affection": {"probabilities": {"0": math.nan}}}},
            {"answers": {"affection": {"probabilities": {"0": True}}}},
            {"answers": {"affection": {"probabilities": {True: 1.0}}}},
            {"answers": {"affection": {"probabilities": {"-1": 1.0}}}},
            {"answers": {"affection": {"probabilities": {"99": 1.0}}}},
            {"answers": {"affection": {"probabilities": {"3": 0.0}}}},
        ]
        for bad in bad_results:
            with self.subTest(bad=bad):
                self.assertIsNone(parse_score(bad))


class BuildInputTests(unittest.TestCase):
    def test_minimal_message_content(self):
        message = SimpleNamespace(content="  thank you nabemono!  ")
        self.assertEqual(
            "Discord message to nabemono:\nthank you nabemono!\n",
            build_input(message),
        )

    def test_includes_author_and_cleans_mentions(self):
        message = SimpleNamespace(
            author=SimpleNamespace(name="alice"),
            content="<@9> thank you so much!",
            mentions=[SimpleNamespace(id=9, name="nabemono")],
        )
        self.assertEqual(
            "Discord message to nabemono:\nalice: @nabemono thank you so much!\n",
            build_input(message),
        )

    def test_handles_empty_or_none_content(self):
        message = SimpleNamespace(author=SimpleNamespace(name="bob"), content=None)
        self.assertEqual("Discord message to nabemono:\nbob:\n", build_input(message))


class ClassifierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.message = SimpleNamespace(
            author=SimpleNamespace(name="alice"),
            content="<@9> thank you nabemono!",
            mentions=[SimpleNamespace(id=9, name="nabemono")],
        )

    async def classify(self, client, prompt="Rate kindness"):
        with (
            patch.object(gemini, "decisions_client", return_value=client),
            patch.object(classifier, "load_affection_classifier", return_value=prompt),
            patch("builtins.print"),
        ):
            return await affection_classifier(self.message)

    def test_affection_prompt_lives_in_prompts_folder(self):
        prompt = prompts.load_affection_classifier()
        self.assertIn("nabemono", prompt)
        self.assertNotIn("{message}", prompt)
        self.assertNotIn("Output:", prompt)

    async def test_sends_score_question_to_gemini_decision_model(self):
        client, create = fake_decisions_client(
            score_answer(score=4.0, probabilities={"3": 0.1, "4": 0.8, "5": 0.1})
        )

        self.assertEqual(2, await self.classify(client, prompt="Judge kindness above."))

        kwargs = create.await_args.kwargs
        self.assertEqual(classifier.GEMINI_DECISION_MODEL, kwargs["model"])
        self.assertEqual(
            "Discord message to nabemono:\nalice: @nabemono thank you nabemono!\n",
            kwargs["input"],
        )
        question = kwargs["questions"]["affection"]
        self.assertEqual("score", question["type"])
        self.assertEqual("Judge kindness above.", question["instructions"])
        self.assertEqual(classifier.SCORE_CRITERIA, question["criteria"])

    async def test_prompt_is_read_from_disk_each_time(self):
        client, create = fake_decisions_client(
            score_answer(score=3.0, probabilities={"3": 1.0}),
            score_answer(score=3.0, probabilities={"3": 1.0}),
        )
        with (
            patch.object(gemini, "decisions_client", return_value=client),
            patch.object(classifier, "load_affection_classifier", side_effect=["PROMPT 1", "PROMPT 2"]),
            patch("builtins.print"),
        ):
            await affection_classifier(self.message)
            await affection_classifier(self.message)

        instructions = [
            call.kwargs["questions"]["affection"]["instructions"]
            for call in create.await_args_list
        ]
        self.assertEqual(["PROMPT 1", "PROMPT 2"], instructions)

    async def test_gemini_error_returns_none(self):
        client, _ = fake_decisions_client(RuntimeError("400 INVALID_ARGUMENT"))

        self.assertIsNone(await self.classify(client))

    async def test_unreadable_decision_returns_none(self):
        client, _ = fake_decisions_client(SimpleNamespace(answers={}))

        self.assertIsNone(await self.classify(client))

    async def test_empty_result_returns_none(self):
        client, _ = fake_decisions_client(None)

        self.assertIsNone(await self.classify(client))

    def test_build_questions_validates_against_genai_sdk_schema(self):
        try:
            from google.genai._gaos import utils
            from google.genai._gaos.types import decisions
        except ImportError:
            self.skipTest("google-genai internal decisions schema unavailable")

        questions = build_questions()
        request = decisions.CreateDecisionRequest(
            input=utils.get_pydantic_model(build_input(self.message), decisions.Input),
            model=classifier.GEMINI_DECISION_MODEL,
            questions=utils.get_pydantic_model(questions, dict[str, decisions.Question]),
        )
        self.assertEqual(classifier.GEMINI_DECISION_MODEL, request.model)
        self.assertEqual("score", request.questions["affection"].type)
        self.assertEqual(len(classifier.SCORE_LEVELS), len(request.questions["affection"].criteria))


if __name__ == "__main__":
    unittest.main()
