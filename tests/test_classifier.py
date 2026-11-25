import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import classifier, gemini
from src.classifier import affection_classifier, parse_score


def fake_client(*side_effect):
    generate = AsyncMock(side_effect=list(side_effect))
    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))), generate


def reply(text):
    return SimpleNamespace(text=text)


class ParseScoreTests(unittest.TestCase):
    def test_plain_integer(self):
        self.assertEqual(2, parse_score("2"))
        self.assertEqual(-3, parse_score(" -3\n"))

    def test_ignores_reasoning_and_takes_final_number(self):
        self.assertEqual(1, parse_score("<think>maybe 5? no, they said thanks</think>1"))
        self.assertEqual(-2, parse_score("Score: -2"))

    def test_unclosed_think_block_has_no_score(self):
        self.assertIsNone(parse_score("<think>still thinking about 4"))

    def test_clamps_to_range(self):
        self.assertEqual(10, parse_score("42"))
        self.assertEqual(-10, parse_score("-99"))

    def test_no_number(self):
        self.assertIsNone(parse_score("neutral"))
        self.assertIsNone(parse_score(None))


class ClassifierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.message = SimpleNamespace(content="thank you nabemono!")

    async def classify(self, client):
        with (
            patch.object(gemini, "client", return_value=client),
            patch.object(classifier, "load_affection_classifier", return_value="Rate: {message}"),
            patch("builtins.print"),
        ):
            return await affection_classifier(self.message)

    async def test_sends_prompt_to_gemini_affection_model(self):
        client, generate = fake_client(reply("2"))

        self.assertEqual(2, await self.classify(client))

        kwargs = generate.await_args.kwargs
        self.assertEqual(classifier.GEMINI_AFFECTION_MODEL, kwargs["model"])
        self.assertEqual("Rate: thank you nabemono!", kwargs["contents"])
        self.assertEqual("MINIMAL", kwargs["config"].thinking_config.thinking_level.name)

    async def test_gemini_error_returns_none(self):
        client, _ = fake_client(RuntimeError("400 INVALID_ARGUMENT"))

        self.assertIsNone(await self.classify(client))

    async def test_unparseable_reply_returns_none(self):
        client, _ = fake_client(reply("they seem nice"))

        self.assertIsNone(await self.classify(client))

    async def test_empty_reply_returns_none(self):
        client, _ = fake_client(reply(None))

        self.assertIsNone(await self.classify(client))


if __name__ == "__main__":
    unittest.main()
