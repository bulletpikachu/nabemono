import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.tools import execute_tool_call, format_search_results


class FormatSearchResultsTests(unittest.TestCase):
    def test_keeps_top_results_and_trims_snippets(self):
        payload = {
            "query": {"original": "nabemono"},
            "web": {
                "results": [
                    {
                        "title": f"result {index}",
                        "url": f"https://example.com/{index}",
                        "description": "word " * 200,
                    }
                    for index in range(10)
                ],
            },
        }

        summary = format_search_results(payload, max_results=3)

        self.assertEqual("nabemono", summary["query"])
        self.assertEqual(3, len(summary["results"]))
        self.assertEqual("https://example.com/0", summary["results"][0]["url"])
        self.assertTrue(summary["results"][0]["content"].endswith("..."))
        self.assertLessEqual(len(summary["results"][0]["content"]), 303)
        self.assertNotIn("note", summary)

    def test_reports_when_no_web_results_are_returned(self):
        payload = {
            "query": {"original": "weather"},
            "web": {"results": []},
        }

        summary = format_search_results(payload)

        self.assertEqual("no results returned", summary["note"])


class WebSearchToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute_tool_call_queries_brave(self):
        payload = {
            "query": {"original": "latest gemini model"},
            "web": {
                "results": [
                    {
                        "title": "Gemini",
                        "url": "https://example.com/gemini",
                        "description": "model notes",
                    }
                ],
            },
        }

        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def json(self, content_type=None):
                return payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            def __init__(self, *args, **kwargs):
                pass

            def get(self, url, headers=None, params=None):
                captured["url"] = url
                captured["headers"] = headers
                captured["params"] = params
                return FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        tool_call = SimpleNamespace(
            name="web_search",
            arguments={"query": "latest gemini model", "time_range": "week"},
        )

        with (
            patch("src.tools.aiohttp.ClientSession", FakeSession),
            patch("src.tools.BRAVE_API_KEY", "test-api-key"),
            patch("builtins.print"),
        ):
            result = await execute_tool_call(SimpleNamespace(), tool_call)

        self.assertEqual(
            "https://api.search.brave.com/res/v1/web/search",
            captured["url"],
        )
        self.assertEqual(
            "test-api-key",
            captured["headers"]["X-Subscription-Token"],
        )
        self.assertEqual(
            {"q": "latest gemini model", "count": 5, "freshness": "pw"},
            captured["params"],
        )
        self.assertEqual(
            "https://example.com/gemini",
            json.loads(result)["results"][0]["url"],
        )


if __name__ == "__main__":
    unittest.main()
