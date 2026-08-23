import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.tools import (
    execute_tool_call,
    extract_page_text,
    format_page_contents,
    format_search_results,
)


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


class ExtractPageTextTests(unittest.TestCase):
    def test_keeps_title_and_visible_text(self):
        html = """
        <html>
          <head><title>Example Page</title>
            <script>alert("no")</script>
            <style>body { color: red; }</style>
          </head>
          <body>
            <nav>skip me</nav>
            <h1>Hello</h1>
            <p>World  from   nabemono</p>
          </body>
        </html>
        """

        title, content = extract_page_text(html)

        self.assertEqual("Example Page", title)
        self.assertIn("Hello", content)
        self.assertIn("World from nabemono", content)
        self.assertNotIn("alert", content)
        self.assertNotIn("skip me", content)
        self.assertNotIn("color: red", content)

    def test_format_page_contents_truncates_and_notes_empty(self):
        summary = format_page_contents(
            "https://example.com",
            "Title",
            "word " * 200,
            max_chars=20,
        )

        self.assertTrue(summary["truncated"])
        self.assertTrue(summary["content"].endswith("..."))
        self.assertLessEqual(len(summary["content"]), 23)

        empty = format_page_contents("https://example.com", "", "")
        self.assertEqual("no readable text found", empty["note"])


class VisitPageToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute_tool_call_reads_html_page(self):
        captured = {}

        async def read_body(n=-1):
            return (
                b"<html><head><title>News</title></head>"
                b"<body><p>Spain won.</p></body></html>"
            )

        class FakeResponse:
            url = "https://example.com/article"
            headers = {"Content-Type": "text/html; charset=utf-8"}
            charset = "utf-8"
            content = SimpleNamespace(read=read_body)

            def raise_for_status(self):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            def __init__(self, *args, **kwargs):
                pass

            def get(self, url, headers=None, allow_redirects=None):
                captured["url"] = url
                captured["headers"] = headers
                captured["allow_redirects"] = allow_redirects
                return FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        tool_call = SimpleNamespace(
            name="visit_page",
            arguments={"url": "https://example.com/article"},
        )

        with (
            patch("src.tools.aiohttp.ClientSession", FakeSession),
            patch("builtins.print"),
        ):
            result = await execute_tool_call(SimpleNamespace(), tool_call)

        payload = json.loads(result)
        self.assertEqual("https://example.com/article", captured["url"])
        self.assertTrue(captured["allow_redirects"])
        self.assertEqual("News", payload["title"])
        self.assertEqual("Spain won.", payload["content"])

    async def test_rejects_non_http_urls(self):
        tool_call = SimpleNamespace(
            name="visit_page",
            arguments={"url": "file:///etc/passwd"},
        )

        with self.assertRaises(ValueError):
            await execute_tool_call(SimpleNamespace(), tool_call)


if __name__ == "__main__":
    unittest.main()
