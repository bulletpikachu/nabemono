import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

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
            def get(self, url, headers=None, params=None, timeout=None):
                captured["url"] = url
                captured["headers"] = headers
                captured["params"] = params
                return FakeResponse()

        tool_call = SimpleNamespace(
            name="web_search",
            arguments={"query": "latest gemini model", "time_range": "week"},
        )

        with (
            patch("src.tools.web.get_http_session", new=AsyncMock(return_value=FakeSession())),
            patch("src.tools.web.BRAVE_API_KEY", "test-api-key"),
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
            status = 200
            reason = "OK"
            url = "https://example.com/article"
            headers = {"Content-Type": "text/html; charset=utf-8"}
            charset = "utf-8"
            content = SimpleNamespace(read=read_body)
            connection = None

            def raise_for_status(self):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            def get(self, url, headers=None, allow_redirects=None, timeout=None):
                captured["url"] = url
                captured["headers"] = headers
                captured["allow_redirects"] = allow_redirects
                return FakeResponse()

        tool_call = SimpleNamespace(
            name="visit_page",
            arguments={"url": "https://example.com/article"},
        )

        with (
            patch("src.http_client.validate_public_url", new=AsyncMock(side_effect=lambda u, **kw: u)),
            patch("src.http_client.get_http_session", new=AsyncMock(return_value=FakeSession())),
            patch("builtins.print"),
        ):
            result = await execute_tool_call(SimpleNamespace(), tool_call)

        payload = json.loads(result)
        self.assertEqual("https://example.com/article", captured["url"])
        self.assertFalse(captured["allow_redirects"])
        self.assertEqual("News", payload["title"])
        self.assertEqual("Spain won.", payload["content"])

    async def test_http_error_returns_json_note_instead_of_raising(self):
        class FakeResponse:
            status = 403
            reason = "Forbidden"
            url = "https://usc.edu/academic-calendar/"
            headers = {"Content-Type": "text/html"}
            connection = None

            def raise_for_status(self):
                raise AssertionError("HTTP errors should be returned to the model")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            def get(self, url, headers=None, allow_redirects=None, timeout=None):
                return FakeResponse()

        tool_call = SimpleNamespace(
            name="visit_page",
            arguments={"url": "https://usc.edu/academic-calendar/"},
        )

        with (
            patch("src.http_client.validate_public_url", new=AsyncMock(side_effect=lambda u, **kw: u)),
            patch("src.http_client.get_http_session", new=AsyncMock(return_value=FakeSession())),
            patch("builtins.print"),
        ):
            result = await execute_tool_call(SimpleNamespace(), tool_call)

        payload = json.loads(result)
        self.assertEqual("https://usc.edu/academic-calendar/", payload["url"])
        self.assertEqual("HTTP 403 Forbidden", payload["error"])
        self.assertIn("try a different URL", payload["note"])

    async def test_rejects_non_http_urls(self):
        tool_call = SimpleNamespace(
            name="visit_page",
            arguments={"url": "file:///etc/passwd"},
        )

        with self.assertRaises(ValueError):
            await execute_tool_call(SimpleNamespace(), tool_call)

    async def test_ssrf_blocks_private_loopback_tailscale_and_redirects(self):
        for blocked in [
            "http://127.0.0.1:8080/admin",
            "http://localhost/secret",
            "http://100.64.0.1:8080/",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/",
            "http://[::1]/",
        ]:
            with self.subTest(url=blocked), self.assertRaisesRegex(ValueError, "local or private"):
                await execute_tool_call(
                    SimpleNamespace(),
                    SimpleNamespace(name="visit_page", arguments={"url": blocked}),
                )

        # Redirect to a private Tailscale/localhost IP must also be blocked.
        class RedirectResponse:
            status = 302
            reason = "Found"
            url = "https://public.example.com/go"
            headers = {"Location": "http://100.64.0.5:8080/internal"}
            connection = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            def get(self, url, headers=None, allow_redirects=None, timeout=None):
                return RedirectResponse()

        import socket
        public_dns = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443))]
        with (
            patch("src.http_client.socket.getaddrinfo", return_value=public_dns),
            patch("src.http_client.get_http_session", new=AsyncMock(return_value=FakeSession())),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ValueError, "local or private"):
                await execute_tool_call(
                    SimpleNamespace(),
                    SimpleNamespace(name="visit_page", arguments={"url": "https://public.example.com/go"}),
                )

    async def test_visit_page_supports_pagination_and_pdf(self):
        # Pagination via start_char
        long_text = "A" * 50 + "B" * 50
        first_page = format_page_contents("https://example.com", "Doc", long_text, max_chars=50, start_char=0)
        self.assertTrue(first_page["truncated"])
        self.assertEqual(50, first_page["next_start_char"])
        self.assertEqual(100, first_page["total_chars"])
        second_page = format_page_contents(
            "https://example.com", "Doc", long_text, max_chars=50, start_char=first_page["next_start_char"]
        )
        self.assertNotIn("truncated", second_page)
        self.assertEqual("B" * 50, second_page["content"])
        self.assertEqual(50, second_page["start_char"])

        # Minimal PDF body extraction
        pdf_bytes = (
            b"%PDF-1.4\n1 0 obj << /Title (Syllabus) >> endobj\n"
            b"2 0 obj << >>\nstream\nBT (Final exam is Dec 18) Tj ET\nendstream\nendobj\n%%EOF"
        )
        with (
            patch(
                "src.tools.web.fetch_public_url",
                new=AsyncMock(return_value=(
                    "https://example.com/syllabus.pdf",
                    200,
                    "OK",
                    {"Content-Type": "application/pdf"},
                    None,
                    pdf_bytes,
                )),
            ),
            patch("builtins.print"),
        ):
            raw_out = await execute_tool_call(
                SimpleNamespace(),
                SimpleNamespace(name="visit_page", arguments={"url": "https://example.com/syllabus.pdf"}),
            )
        payload = json.loads(raw_out)
        self.assertEqual("Syllabus", payload["title"])
        self.assertIn("Final exam is Dec 18", payload["content"])


class InterimMessageToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute_tool_call_sends_discord_message(self):
        sent = SimpleNamespace(
            id=555,
            channel=SimpleNamespace(id=10),
            created_at=datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc),
        )
        original_message = SimpleNamespace(
            channel=SimpleNamespace(
                id=10,
                send=AsyncMock(return_value=sent),
            ),
        )
        tool_call = SimpleNamespace(
            name="interim_message",
            arguments={"message": "let me search that up.."},
        )

        with patch("builtins.print"):
            result = await execute_tool_call(original_message, tool_call)

        payload = json.loads(result)
        original_message.channel.send.assert_awaited_once_with(
            "let me search that up..",
        )
        self.assertEqual("sent", payload["status"])
        self.assertEqual(555, payload["message_id"])
        self.assertEqual(10, payload["channel_id"])
        self.assertEqual(
            "2026-09-01T12:00:00+00:00",
            payload["created_at"],
        )

    async def test_rejects_empty_message(self):
        tool_call = SimpleNamespace(
            name="interim_message",
            arguments={"message": "   "},
        )

        with self.assertRaises(ValueError):
            await execute_tool_call(SimpleNamespace(channel=SimpleNamespace()), tool_call)


class ChannelHistoryToolTests(unittest.IsolatedAsyncioTestCase):
    def make_message(self, message_id, author, content, created_at=None):
        timestamp = created_at or datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
        return SimpleNamespace(
            id=message_id,
            author=SimpleNamespace(
                id=author,
                name=author,
                display_name=author,
                global_name=author,
            ),
            content=content,
            created_at=timestamp,
            reference=None,
            attachments=[],
        )

    def make_channel(self, messages):
        channel = SimpleNamespace(id=10, history_kwargs=None)

        def history(**kwargs):
            channel.history_kwargs = kwargs

            async def iterator():
                for message in messages:
                    yield message

            return iterator()

        channel.history = history
        return channel

    async def test_reads_current_channel_oldest_first(self):
        newer = self.make_message(2, "bushima", "later")
        older = self.make_message(1, "nabemono", "earlier")
        channel = self.make_channel([newer, older])
        original_message = SimpleNamespace(channel=channel)
        tool_call = SimpleNamespace(
            name="read_channel_history",
            arguments={"limit": 10},
        )

        with patch("builtins.print"):
            result = await execute_tool_call(original_message, tool_call)

        payload = json.loads(result)
        self.assertEqual(10, payload["channel_id"])
        self.assertEqual(["earlier", "later"], [item["content"] for item in payload["messages"]])
        self.assertEqual(10, channel.history_kwargs["limit"])
        self.assertIsNone(channel.history_kwargs["before"])
        self.assertNotIn("channel_id", tool_call.arguments)

    async def test_searches_current_channel_only(self):
        messages = [
            self.make_message(3, "bushima", "I want pizza"),
            self.make_message(2, "nabemono", "ok"),
            self.make_message(1, "bushima", "hello"),
        ]
        channel = self.make_channel(messages)
        tool_call = SimpleNamespace(
            name="read_channel_history",
            arguments={"query": "PIZZA", "limit": 5},
        )

        with patch("builtins.print"):
            result = await execute_tool_call(SimpleNamespace(channel=channel), tool_call)

        payload = json.loads(result)
        self.assertEqual("PIZZA", payload["query"])
        self.assertEqual(["I want pizza"], [item["content"] for item in payload["messages"]])
        self.assertGreaterEqual(channel.history_kwargs["limit"], 5)

    async def test_filters_by_author(self):
        messages = [
            self.make_message(2, "bushima", "mine"),
            self.make_message(1, "nabemono", "not mine"),
        ]
        channel = self.make_channel(messages)
        tool_call = SimpleNamespace(
            name="read_channel_history",
            arguments={"author": "bushima"},
        )

        with patch("builtins.print"):
            result = await execute_tool_call(SimpleNamespace(channel=channel), tool_call)

        payload = json.loads(result)
        self.assertEqual(["mine"], [item["content"] for item in payload["messages"]])


class SendFileToolTests(unittest.IsolatedAsyncioTestCase):
    def make_message(self):
        sent = SimpleNamespace(
            id=777,
            created_at=datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc),
        )
        channel = SimpleNamespace(id=10, send=AsyncMock(return_value=sent))
        return SimpleNamespace(channel=channel)

    async def test_sends_txt_file_to_current_channel(self):
        original_message = self.make_message()
        tool_call = SimpleNamespace(
            name="send_file",
            arguments={
                "filename": "../../secret notes.txt",
                "content": "channel summary",
                "format": "txt",
                "caption": "here you go",
            },
        )

        with patch("builtins.print"):
            result = await execute_tool_call(original_message, tool_call)

        payload = json.loads(result)
        send = original_message.channel.send
        send.assert_awaited_once()
        kwargs = send.await_args.kwargs
        self.assertEqual("here you go", kwargs["content"])
        self.assertEqual("secret notes.txt", kwargs["file"].filename)
        kwargs["file"].fp.seek(0)
        self.assertEqual(b"channel summary", kwargs["file"].fp.read())
        self.assertEqual("sent", payload["status"])
        self.assertEqual("secret notes.txt", payload["filename"])
        self.assertEqual("txt", payload["format"])
        self.assertEqual(10, payload["channel_id"])

    async def test_sends_docx_file(self):
        original_message = self.make_message()
        tool_call = SimpleNamespace(
            name="send_file",
            arguments={
                "filename": "summary",
                "content": "hello\nworld",
                "format": "docx",
            },
        )

        with patch("builtins.print"):
            result = await execute_tool_call(original_message, tool_call)

        payload = json.loads(result)
        uploaded = original_message.channel.send.await_args.kwargs["file"]
        uploaded.fp.seek(0)
        self.assertEqual(b"PK", uploaded.fp.read(2))
        self.assertEqual("summary.docx", uploaded.filename)
        self.assertEqual("docx", payload["format"])

    async def test_rejects_empty_content_and_unknown_format(self):
        original_message = self.make_message()
        with self.assertRaises(ValueError):
            await execute_tool_call(
                original_message,
                SimpleNamespace(
                    name="send_file",
                    arguments={"filename": "a.txt", "content": "  ", "format": "txt"},
                ),
            )
        with self.assertRaises(ValueError):
            await execute_tool_call(
                original_message,
                SimpleNamespace(
                    name="send_file",
                    arguments={"filename": "a.pdf", "content": "hi", "format": "pdf"},
                ),
            )

    async def test_sends_markdown_csv_and_json_files(self):
        for fmt, body in [
            ("md", "# Notes\n- item 1"),
            ("csv", "a,b\n1,2"),
            ("json", '{"ok": true}'),
            ("py", "print('hi')"),
        ]:
            original_message = self.make_message()
            with patch("builtins.print"):
                result = await execute_tool_call(
                    original_message,
                    SimpleNamespace(
                        name="send_file",
                        arguments={"filename": "out", "content": body, "format": fmt},
                    ),
                )
            payload = json.loads(result)
            self.assertEqual(f"out.{fmt}", payload["filename"])
            self.assertEqual(fmt, payload["format"])

    def test_build_docx_renders_markdown_headings_lists_code_and_emphasis(self):
        from src.tools.files import build_docx_file

        recorded = []

        class FakeRun:
            def __init__(self, text):
                self.text = text
                self.bold = False
                self.italic = False
                self.font = SimpleNamespace(name=None)

        class FakeParagraph:
            def __init__(self, style=None):
                self.style = style
                self.runs = []

            def add_run(self, text):
                run = FakeRun(text)
                self.runs.append(run)
                return run

        class FakeDocument:
            def add_heading(self, text, level=1):
                recorded.append(("heading", level, text))

            def add_paragraph(self, text="", style=None):
                para = FakeParagraph(style=style)
                if text:
                    para.add_run(text)
                recorded.append(("para", style, para))
                return para

            def save(self, buf):
                buf.write(b"PK-fake-docx")

        md = (
            "# Title\n\n"
            "- **bold** and *italic* and `code`\n"
            "1. numbered item\n"
            "```python\n"
            "x = 1\n"
            "```\n"
        )
        with patch.dict("sys.modules", {"docx": SimpleNamespace(Document=FakeDocument)}):
            out = build_docx_file(md)

        self.assertEqual(b"PK-fake-docx", out)
        self.assertEqual(("heading", 1, "Title"), recorded[0])
        bullet_para = recorded[1][2]
        self.assertEqual("List Bullet", recorded[1][1])
        self.assertTrue(any(r.text == "bold" and r.bold for r in bullet_para.runs))
        self.assertTrue(any(r.text == "italic" and r.italic for r in bullet_para.runs))
        self.assertTrue(any(r.text == "code" and r.font.name == "Courier New" for r in bullet_para.runs))
        self.assertEqual("List Number", recorded[2][1])
        code_para = recorded[3][2]
        self.assertEqual("x = 1", code_para.runs[0].text)
        self.assertEqual("Courier New", code_para.runs[0].font.name)


class ReadAttachmentToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_text_pdf_docx_and_enforces_channel_isolation(self):
        import io
        import zipfile
        from src import attachments as attachment_registry

        # Text attachment
        text_file = attachment_registry.StoredFile(
            attachment_id=1,
            filename="homework.py",
            content_type="text/x-python",
            size=20,
            data=b"def add(a, b):\n    return a + b\n",
        )
        attachment_registry.register(text_file, channel_id=10)
        self.addCleanup(attachment_registry.unregister, text_file)

        # Minimal DOCX zip (works even without python-docx installed)
        docx_buf = io.BytesIO()
        with zipfile.ZipFile(docx_buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Hello from docx</w:t></w:r></w:p></w:body></w:document>",
            )
        docx_file = attachment_registry.StoredFile(
            attachment_id=2,
            filename="report.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            size=len(docx_buf.getvalue()),
            data=docx_buf.getvalue(),
        )
        attachment_registry.register(docx_file, channel_id=10)
        self.addCleanup(attachment_registry.unregister, docx_file)

        # Unsupported binary attachment
        bin_file = attachment_registry.StoredFile(
            attachment_id=3,
            filename="archive.bin",
            content_type="application/octet-stream",
            size=8,
            data=b"\x00\x01\x02\x03",
        )
        attachment_registry.register(bin_file, channel_id=10)
        self.addCleanup(attachment_registry.unregister, bin_file)

        msg_ch10 = SimpleNamespace(channel=SimpleNamespace(id=10))
        msg_ch99 = SimpleNamespace(channel=SimpleNamespace(id=99))

        with patch("builtins.print"):
            out_py = json.loads(
                await execute_tool_call(
                    msg_ch10, SimpleNamespace(name="read_attachment", arguments={"file_id": text_file.file_id})
                )
            )
            out_docx = json.loads(
                await execute_tool_call(
                    msg_ch10, SimpleNamespace(name="read_attachment", arguments={"file_id": docx_file.file_id})
                )
            )
            out_bin = json.loads(
                await execute_tool_call(
                    msg_ch10, SimpleNamespace(name="read_attachment", arguments={"file_id": bin_file.file_id})
                )
            )
            out_other_channel = json.loads(
                await execute_tool_call(
                    msg_ch99, SimpleNamespace(name="read_attachment", arguments={"file_id": text_file.file_id})
                )
            )

        self.assertTrue(out_py["readable"])
        self.assertIn("return a + b", out_py["content"])
        self.assertTrue(out_docx["readable"])
        self.assertEqual("Hello from docx", out_docx["content"])
        self.assertFalse(out_bin["readable"])
        self.assertIn("unsupported", out_bin["note"])
        self.assertFalse(out_other_channel["found"])


class CalculateToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_evaluates_math_stats_units_and_dates(self):
        cases = [
            ("2 + 3 * 4", 14),
            ("round(sqrt(2), 4)", 1.4142),
            ("mean([80, 90, 100])", 90),
            ("round(convert(72, 'f', 'c'), 2)", 22.22),
            ("convert(5, 'km', 'm')", 5000),
            ("days_between('2026-12-05', '2026-12-25')", 20),
            ("add_days('2026-12-05', 10)", "2026-12-15"),
            ("convert_tz('2026-12-05T12:00:00', 'America/New_York', 'America/Los_Angeles')", "2026-12-05T15:00:00-05:00"),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr), patch("builtins.print"):
                raw = await execute_tool_call(
                    SimpleNamespace(),
                    SimpleNamespace(name="calculate", arguments={"expression": expr}),
                )
                payload = json.loads(raw)
                self.assertEqual(expected, payload["result"])

    async def test_rejects_unsafe_or_abusive_expressions(self):
        for bad in [
            "__import__('os').system('echo hi')",
            "(1).__class__.__mro__",
            "10 ** 5000",
            "factorial(500)",
            "'a' * 1000000",
        ]:
            with self.subTest(expr=bad), self.assertRaises(ValueError):
                await execute_tool_call(
                    SimpleNamespace(),
                    SimpleNamespace(name="calculate", arguments={"expression": bad}),
                )


if __name__ == "__main__":
    unittest.main()
