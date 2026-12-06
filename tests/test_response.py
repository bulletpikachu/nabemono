import asyncio
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from src.response import (
    ResponseError,
    _history_to_messages,
    _request_completion,
    _tool_definitions,
    get_response,
)
from src.short_term_memory import MemoryManager


FALLBACK = "fallback reply"
PROMPT = ("system", [{"type": "user_input", "content": [{"type": "text", "text": "bushima: hi"}]}])


class HybridToolCallingTests(unittest.IsolatedAsyncioTestCase):
    def make_message(self, id=100, channel_id=10):
        return SimpleNamespace(
            id=id,
            attachments=[],
            author=SimpleNamespace(id=1, name="bushima"),
            channel=SimpleNamespace(id=channel_id),
            content="remind me in 5 seconds",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            mentions=[],
        )

    def make_completion(
        self,
        content="done.",
        tool_calls=None,
        thought=None,
    ):
        reasoning_details = (
            [{"type": "reasoning.summary", "summary": thought}]
            if thought
            else []
        )
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls or [],
                    "reasoning_details": reasoning_details,
                },
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
            "model": "test-model",
        }

    async def test_executes_custom_tool_and_dumps_full_turn(self):
        message = self.make_message()
        memory = MemoryManager(max_messages=10)
        await memory.add_message(message)

        function_call = {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "reminder",
                "arguments": json.dumps({
                    "seconds": 5,
                    "reminder_message": "hi",
                }),
            },
        }
        first = self.make_completion(
            content=None,
            tool_calls=[function_call],
            thought="I should create a reminder.",
        )
        second = self.make_completion(
            content="ok i'll remind you.",
            thought="The reminder was created.",
        )

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=(
                "system",
                [{
                    "type": "user_input",
                    "content": [{"type": "text", "text": "bushima: remind me in 5 seconds"}],
                }],
            ))),
            patch(
                "src.response._request_completion",
                new=AsyncMock(side_effect=[first, second]),
            ) as request_completion,
            patch(
                "src.response.execute_tool_call",
                new=AsyncMock(return_value="Reminder task created!"),
            ) as execute_tool_call,
        ):
            output, analytics = await get_response(message, memory=memory)

        self.assertEqual(["ok i'll remind you"], output)
        self.assertEqual(1, analytics["tool_steps"])
        self.assertEqual(
            [
                "I should create a reminder.",
                "The reminder was created.",
            ],
            analytics["thought_signatures"],
        )
        self.assertEqual("reminder", analytics["tool_results"][0]["name"])
        self.assertEqual(
            "Reminder task created!",
            analytics["tool_results"][0]["result"],
        )
        self.assertEqual(2, request_completion.await_count)
        execute_tool_call.assert_awaited_once()

        stored = memory.get_messages(message.channel.id)[0]
        step_types = [step["type"] for step in stored.steps_dump]
        self.assertEqual(
            ["user_input", "function_call", "function_result", "assistant_message"],
            step_types,
        )
        self.assertEqual("call_1", stored.steps_dump[2]["call_id"])
        self.assertEqual(
            "Reminder task created!",
            stored.steps_dump[2]["result"][0]["text"],
        )

        tool_definitions = _tool_definitions()
        tool_names = [tool["function"]["name"] for tool in tool_definitions]
        self.assertIn("reminders", tool_names)
        self.assertIn("canvas_upcoming", tool_names)
        self.assertIn("canvas_search", tool_names)
        self.assertIn("interim_message", tool_names)
        self.assertIn("web_search", tool_names)
        self.assertIn("visit_page", tool_names)
        self.assertIn("read_channel_history", tool_names)
        self.assertIn("send_file", tool_names)
        self.assertIn("read_attachment", tool_names)
        self.assertIn("calculate", tool_names)

    async def test_interim_message_is_collected_in_analytics(self):
        sent = SimpleNamespace(
            id=555,
            channel=SimpleNamespace(id=10),
            created_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
        )
        message = self.make_message()
        message.channel.send = AsyncMock(return_value=sent)
        memory = MemoryManager(max_messages=10)
        await memory.add_message(message)

        first = self.make_completion(
            content=None,
            tool_calls=[{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "interim_message",
                    "arguments": json.dumps({
                        "message": "let me search that up..",
                    }),
                },
            }],
            thought="I should tell them I'm looking it up.",
        )
        second = self.make_completion(
            content="spain won.",
            thought="I found the answer.",
        )

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=(
                "system",
                [{
                    "type": "user_input",
                    "content": [{"type": "text", "text": "bushima: Who won the world cup?"}],
                }],
            ))),
            patch(
                "src.response._request_completion",
                new=AsyncMock(side_effect=[first, second]),
            ),
        ):
            output, analytics = await get_response(message, memory=memory)

        self.assertEqual(["spain won"], output)
        self.assertEqual(1, analytics["tool_steps"])
        self.assertEqual("interim_message", analytics["tool_results"][0]["name"])
        self.assertEqual(1, len(analytics["interim_messages"]))
        self.assertEqual(555, analytics["interim_messages"][0]["message_id"])
        self.assertEqual(
            "2026-01-01T00:00:01+00:00",
            analytics["interim_messages"][0]["created_at"],
        )
        message.channel.send.assert_awaited_once_with("let me search that up..")

    async def test_tool_error_is_json_and_continues_the_turn(self):
        message = self.make_message()
        memory = MemoryManager(max_messages=10)
        await memory.add_message(message)

        first = self.make_completion(
            content=None,
            tool_calls=[{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "visit_page",
                    "arguments": json.dumps({
                        "url": "https://usc.edu/academic-calendar/",
                    }),
                },
            }],
        )
        second = self.make_completion(
            content="that page blocked me, let me try another source.",
        )

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=(
                "system",
                [{
                    "type": "user_input",
                    "content": [{"type": "text", "text": "bushima: what's USC's next academic break?"}],
                }],
            ))),
            patch(
                "src.response._request_completion",
                new=AsyncMock(side_effect=[first, second]),
            ) as request_completion,
            patch(
                "src.response.execute_tool_call",
                new=AsyncMock(side_effect=RuntimeError(
                    "403, message='Forbidden', url='https://usc.edu/academic-calendar/'"
                )),
            ),
        ):
            output, analytics = await get_response(message, memory=memory)

        self.assertEqual(
            ["that page blocked me, let me try another source"],
            output,
        )
        result = json.loads(analytics["tool_results"][0]["result"])
        self.assertEqual("visit_page", result["tool"])
        self.assertIn("403", result["error"])
        self.assertIn("try a different", result["note"])

        followup_history = request_completion.call_args_list[1].args[1]
        tool_result = next(
            step for step in followup_history if step.get("type") == "function_result"
        )
        self.assertEqual("visit_page", tool_result["name"])
        self.assertEqual("call_1", tool_result["call_id"])
        self.assertEqual(result, json.loads(tool_result["result"][0]["text"]))

        chat_messages = _history_to_messages(followup_history)
        tool_message = next(
            item for item in chat_messages if item.get("role") == "tool"
        )
        self.assertEqual("call_1", tool_message["tool_call_id"])
        self.assertEqual("visit_page", tool_message["name"])
        self.assertEqual(analytics["tool_results"][0]["result"], tool_message["content"])


class FallbackTests(unittest.IsolatedAsyncioTestCase):
    def make_message(self):
        return SimpleNamespace(
            id=100,
            attachments=[],
            author=SimpleNamespace(id=1, name="bushima"),
            channel=SimpleNamespace(id=10),
            content="hi",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            mentions=[],
        )

    async def run_with(self, request_side_effect, memory=None):
        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=request_side_effect)),
            patch("src.response.RESPONSE_FALLBACK_MESSAGE", FALLBACK),
            patch("src.response.execute_tool_call", new=AsyncMock(return_value="ok")),
            patch("builtins.print"),
        ):
            return await get_response(self.make_message(), memory=memory)

    async def test_request_failure_returns_fallback_and_records_error(self):
        output, analytics = await self.run_with(ResponseError("HTTP 502: upstream"))

        self.assertEqual([FALLBACK], output)
        self.assertIn("HTTP 502", analytics["error"])

    async def test_failure_does_not_store_a_partial_turn(self):
        memory = MemoryManager(max_messages=10)
        await memory.add_message(self.make_message())

        await self.run_with(ResponseError("boom"), memory=memory)

        self.assertEqual([], memory.get_messages(10)[0].steps_dump)

    async def test_no_choices_returns_fallback(self):
        output, _ = await self.run_with([{"choices": [], "usage": {}}])

        self.assertEqual([FALLBACK], output)

    async def test_empty_reply_returns_fallback(self):
        empty = {"choices": [{"message": {"role": "assistant", "content": ""}}], "usage": {}}

        output, _ = await self.run_with([empty])

        self.assertEqual([FALLBACK], output)

    def tool_call_round(self, n):
        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": f"c{n}", "type": "function",
            "function": {"name": "list_reminders", "arguments": "{}"},
        }]}}], "usage": {}}

    async def test_tool_limit_sends_limit_message_not_fallback(self):
        with patch("src.response.RESPONSE_TOOL_LIMIT_MESSAGE", "out of tools. say continue."):
            output, analytics = await self.run_with([self.tool_call_round(n) for n in range(8)])

        self.assertEqual(["out of tools. say continue."], output)
        self.assertEqual(8, analytics["tool_steps"])
        self.assertTrue(analytics["tool_limit_reached"])
        self.assertNotIn("error", analytics)

    async def test_tool_limit_turn_is_saved_for_continue(self):
        memory = MemoryManager(max_messages=10)
        await memory.add_message(self.make_message())

        with patch("src.response.RESPONSE_TOOL_LIMIT_MESSAGE", "out of tools."):
            await self.run_with([self.tool_call_round(n) for n in range(8)], memory=memory)

        steps = memory.get_messages(10)[0].steps_dump
        types = [step["type"] for step in steps]
        self.assertEqual("user_input", types[0])
        self.assertEqual(8, types.count("function_call"))
        self.assertEqual(8, types.count("function_result"))
        self.assertEqual({"type": "assistant_message", "content": [{"type": "text", "text": "out of tools."}]},
                         steps[-1])
        # Replayed on the next turn as well-formed chat messages: every call
        # answered by its result, closed by the limit message.
        messages = _history_to_messages(steps)
        self.assertEqual(8, sum(1 for m in messages if m["role"] == "tool"))
        self.assertEqual({"role": "assistant", "content": "out of tools."}, messages[-1])

    async def test_tool_round_limit_is_configurable(self):
        with (
            patch("src.response.MAX_TOOL_ROUNDS", 2),
            patch("src.response.RESPONSE_TOOL_LIMIT_MESSAGE", "limit"),
        ):
            output, analytics = await self.run_with([self.tool_call_round(n) for n in range(2)])

        self.assertEqual(["limit"], output)
        self.assertEqual(2, analytics["tool_steps"])

    async def test_long_limit_message_fits_discord(self):
        with patch("src.response.RESPONSE_TOOL_LIMIT_MESSAGE", "x" * 2500):
            output, _ = await self.run_with([self.tool_call_round(n) for n in range(8)])

        self.assertEqual(2000, len(output[0]))

    async def test_prompt_build_failure_returns_fallback(self):
        with (
            patch("src.response.build_prompt", new=AsyncMock(side_effect=RuntimeError("bad prompt"))),
            patch("src.response.RESPONSE_FALLBACK_MESSAGE", FALLBACK),
            patch("builtins.print"),
        ):
            output, _ = await get_response(self.make_message())

        self.assertEqual([FALLBACK], output)

    async def test_cancellation_propagates_without_fallback_or_partial_memory(self):
        memory = MemoryManager(max_messages=10)
        message = self.make_message()
        await memory.add_message(message)
        committed = []

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=asyncio.CancelledError())),
            patch("builtins.print"),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await get_response(message, memory=memory, on_commit=lambda: committed.append(True))

        self.assertEqual([], committed)
        self.assertEqual([], memory.get_messages(10)[0].steps_dump)

    async def test_committing_tool_calls_on_commit_before_execution_while_readonly_does_not(self):
        message = self.make_message()
        memory = MemoryManager(max_messages=10)
        await memory.add_message(message)
        events = []

        readonly_round = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "web_search", "arguments": json.dumps({"query": "rice"})},
        }]}}], "usage": {}}
        committing_round = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c2", "type": "function",
            "function": {"name": "reminders", "arguments": json.dumps({"action": "create", "reminder_message": "rice", "seconds": 60})},
        }]}}], "usage": {}}
        final_round = {"choices": [{"message": {"role": "assistant", "content": "set."}}], "usage": {}}

        async def fake_execute(msg, call):
            events.append(("exec", call.name))
            return "ok"

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch(
                "src.response._request_completion",
                new=AsyncMock(side_effect=[readonly_round, committing_round, final_round]),
            ),
            patch("src.response.execute_tool_call", new=fake_execute),
            patch("builtins.print"),
        ):
            await get_response(message, memory=memory, on_commit=lambda: events.append(("commit", None)))

        # web_search runs before commit; reminders(create) triggers commit right before executing.
        self.assertEqual(("exec", "web_search"), events[0])
        self.assertEqual(("commit", None), events[1])
        self.assertEqual(("exec", "reminders"), events[2])

    async def test_anchor_message_stores_steps_while_owner_message_runs_tools(self):
        owner = SimpleNamespace(
            id=100, attachments=[], author=SimpleNamespace(id=1, name="alice"),
            channel=SimpleNamespace(id=10), content="@nabemono remind me",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), mentions=[],
        )
        anchor = SimpleNamespace(
            id=101, attachments=[], author=SimpleNamespace(id=2, name="bob"),
            channel=SimpleNamespace(id=10), content="she means in 5 minutes",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), mentions=[],
        )
        memory = MemoryManager(max_messages=10)
        await memory.add_message(owner)
        await memory.add_message(anchor)

        tool_round = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "reminders", "arguments": json.dumps({"action": "create", "reminder_message": "x", "seconds": 300})},
        }]}}], "usage": {}}
        final_round = {"choices": [{"message": {"role": "assistant", "content": "ok."}}], "usage": {}}
        tool_authors = []

        async def fake_execute(msg, call):
            tool_authors.append(msg.author.name)
            return "ok"

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)) as mocked_build,
            patch("src.response._request_completion", new=AsyncMock(side_effect=[tool_round, final_round])),
            patch("src.response.execute_tool_call", new=fake_execute),
            patch("builtins.print"),
        ):
            await get_response(owner, memory=memory, anchor_message=anchor)

        self.assertEqual(["alice"], tool_authors)
        self.assertEqual(anchor, mocked_build.await_args.kwargs["anchor_message"])
        stored_owner, stored_anchor = memory.get_messages(10)
        self.assertEqual([], stored_owner.steps_dump)
        self.assertTrue(any(step["type"] == "assistant_message" for step in stored_anchor.steps_dump))

    async def test_readonly_tool_batch_runs_in_parallel_and_preserves_order(self):
        message = self.make_message()
        memory = MemoryManager(max_messages=10)
        await memory.add_message(message)

        both_started = asyncio.Event()
        started = []

        async def slow_execute(msg, call):
            started.append(call.name)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=1.0)
            return f"result:{call.id}"

        batch_round = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "a"})}},
            {"id": "c2", "type": "function", "function": {"name": "persona_search", "arguments": json.dumps({"query": "b"})}},
        ]}}], "usage": {}}
        final_round = {"choices": [{"message": {"role": "assistant", "content": "done."}}], "usage": {}}

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=[batch_round, final_round])),
            patch("src.response.execute_tool_call", new=slow_execute),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(message, memory=memory)

        self.assertEqual(["done"], output)
        self.assertEqual(["result:c1", "result:c2"], [r["result"] for r in analytics["tool_results"]])

    async def test_malformed_json_arguments_return_validation_error(self):
        message = self.make_message()
        bad_round = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "reminders", "arguments": "{not-valid-json"}},
        ]}}], "usage": {}}
        final_round = {"choices": [{"message": {"role": "assistant", "content": "fixed."}}], "usage": {}}
        committed = []

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=[bad_round, final_round])),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(message, on_commit=lambda: committed.append(True))

        self.assertEqual(["fixed"], output)
        err_payload = json.loads(analytics["tool_results"][0]["result"])
        self.assertIn("malformed JSON", err_payload["error"])
        self.assertIn("invalid arguments for reminders", err_payload["note"])
        self.assertNotIn("another URL", err_payload["note"])

    async def test_interim_message_does_not_commit_and_deletes_on_cancel(self):
        sent = SimpleNamespace(
            id=555,
            channel=SimpleNamespace(id=10),
            created_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
            delete=AsyncMock(),
        )
        message = self.make_message()
        message.channel.send = AsyncMock(return_value=sent)
        committed = []

        interim_round = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "interim_message", "arguments": json.dumps({"message": "hold on"})}},
        ]}}], "usage": {}}

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=[interim_round, asyncio.CancelledError()])),
            patch("builtins.print"),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await get_response(message, on_commit=lambda: committed.append(True))

        self.assertEqual([], committed)
        sent.delete.assert_awaited_once()


class RequestCompletionTests(unittest.IsolatedAsyncioTestCase):
    """Runs _request_completion against a local HTTP server."""

    async def asyncSetUp(self):
        self.requests = []
        self.responses = []
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.handle)
        self.server = TestServer(app)
        await self.server.start_server()
        self.patches = [
            patch("src.response.RESPONSE_API_URL", str(self.server.make_url("/v1"))),
            patch("src.response.RESPONSE_API_KEY", "sk-test"),
            patch("src.response.RESPONSE_MODEL", "deepseek-test"),
            patch("src.response.RETRY_DEFAULT_SECONDS", 0),
            patch("src.vision.RESPONSE_IMAGE_MODE", "describe"),
            patch("builtins.print"),
        ]
        for item in self.patches:
            item.start()

    async def asyncTearDown(self):
        for item in reversed(self.patches):
            item.stop()
        await self.server.close()

    async def handle(self, request):
        self.requests.append({
            "auth": request.headers.get("Authorization"),
            "body": await request.json(),
        })
        status, body, headers = self.responses.pop(0)
        return web.json_response(body, status=status, headers=headers)

    def ok(self, text="hello"):
        return (200, {"choices": [{"message": {"role": "assistant", "content": text}}]}, {})

    async def test_sends_model_key_tools_and_text_only_messages(self):
        self.responses.append(self.ok())

        result = await _request_completion("be nabemono", [
            {"type": "user_input", "content": [{"type": "text", "text": "bushima: hi\n[img1: a cat]"}]},
        ])

        self.assertEqual("hello", result["choices"][0]["message"]["content"])
        sent = self.requests[0]
        self.assertEqual("Bearer sk-test", sent["auth"])
        self.assertEqual("deepseek-test", sent["body"]["model"])
        self.assertNotIn("reasoning", sent["body"])
        self.assertEqual({"role": "system", "content": "be nabemono"}, sent["body"]["messages"][0])
        self.assertEqual(
            {"role": "user", "content": "bushima: hi\n[img1: a cat]"},
            sent["body"]["messages"][1],
        )
        self.assertIn("inspect_image", [t["function"]["name"] for t in sent["body"]["tools"]])

    async def test_reasoning_effort_is_sent_only_when_set(self):
        self.responses += [self.ok(), self.ok()]

        with patch("src.response.RESPONSE_REASONING_EFFORT", ""):
            await _request_completion("s", [])
        with patch("src.response.RESPONSE_REASONING_EFFORT", "high"):
            await _request_completion("s", [])

        self.assertNotIn("reasoning_effort", self.requests[0]["body"])
        self.assertEqual("high", self.requests[1]["body"]["reasoning_effort"])

    async def test_retries_once_on_503_using_retry_after(self):
        self.responses += [(503, {"error": "busy"}, {"Retry-After": "0"}), self.ok("second try")]

        result = await _request_completion("s", [])

        self.assertEqual("second try", result["choices"][0]["message"]["content"])
        self.assertEqual(2, len(self.requests))

    async def test_gives_up_after_second_503(self):
        self.responses += [(503, {"error": "busy"}, {"Retry-After": "0"})] * 2

        with self.assertRaises(ResponseError):
            await _request_completion("s", [])
        self.assertEqual(2, len(self.requests))

    async def test_does_not_retry_other_errors(self):
        self.responses.append((502, {"error": {"message": "Upstream request failed"}}, {}))

        with self.assertRaisesRegex(ResponseError, "HTTP 502"):
            await _request_completion("s", [])
        self.assertEqual(1, len(self.requests))

    async def test_timeout_raises_response_error(self):
        # A separate server whose handler outlasts the client timeout.
        app = web.Application()

        async def sleepy(request):
            await asyncio.sleep(1)
            return web.json_response({})

        app.router.add_post("/v1/chat/completions", sleepy)
        slow_server = TestServer(app)
        await slow_server.start_server()
        try:
            with (
                patch("src.response.RESPONSE_API_URL", str(slow_server.make_url("/v1"))),
                patch("src.response.RESPONSE_TIMEOUT", 0.1),
            ):
                with self.assertRaisesRegex(ResponseError, "Timeout"):
                    await _request_completion("s", [])
        finally:
            await slow_server.close()


class ChunkedContentTests(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_chunks_are_split_from_reply_text(self):
        message = SimpleNamespace(
            id=100, attachments=[], author=SimpleNamespace(id=1, name="bushima"),
            channel=SimpleNamespace(id=10), content="hi",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), mentions=[],
        )
        reply = {"choices": [{"message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "apples are pomes, oranges are citrus."}]},
            {"type": "text", "text": "Ok"},
        ]}}], "usage": {"prompt_tokens": 1, "completion_tokens": 45}}

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(return_value=reply)),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(message)

        self.assertEqual(["Ok"], output)
        self.assertEqual(["apples are pomes, oranges are citrus."], analytics["thought_signatures"])
        self.assertNotIn("error", analytics)


class BridgeReasoningTests(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_content_and_tokens_reach_analytics(self):
        message = SimpleNamespace(
            id=100, attachments=[], author=SimpleNamespace(id=1, name="bushima"),
            channel=SimpleNamespace(id=10), content="hi",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), mentions=[],
        )
        reply = {"choices": [{"message": {
            "role": "assistant", "content": "Ok", "reasoning_content": "apples are pomes.",
        }}], "usage": {"prompt_tokens": 10, "completion_tokens": 45,
                       "completion_tokens_details": {"reasoning_tokens": 40}}}

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(return_value=reply)),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(message)

        self.assertEqual(["Ok"], output)
        self.assertEqual(["apples are pomes."], analytics["thought_signatures"])
        self.assertEqual(40, analytics["thought_tokens"])
        self.assertEqual(45, analytics["output_tokens"])


class HistoryConversionTests(unittest.TestCase):
    def test_tool_round_trip_becomes_chat_messages(self):
        messages = _history_to_messages([
            {"type": "user_input", "content": [{"type": "text", "text": "hi"}]},
            {"type": "function_call", "id": "c1", "name": "web_search", "arguments": {"query": "x"}},
            {"type": "function_result", "name": "web_search", "call_id": "c1",
             "result": [{"type": "text", "text": "found"}]},
            {"type": "assistant_message", "content": [{"type": "text", "text": "done"}]},
        ])

        self.assertEqual([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "web_search", "arguments": json.dumps({"query": "x"})},
            }]},
            {"role": "tool", "tool_call_id": "c1", "content": "found", "name": "web_search"},
            {"role": "assistant", "content": "done"},
        ], messages)


    def test_consecutive_user_turns_become_one_message(self):
        messages = _history_to_messages([
            {"type": "user_input", "content": [{"type": "text", "text": "alice: hi"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "bob: yo"}]},
            {"type": "assistant_message", "content": [{"type": "text", "text": "hey"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "carol: sup"}]},
        ])

        self.assertEqual([
            {"role": "user", "content": "alice: hi\nbob: yo"},
            {"role": "assistant", "content": "hey"},
            {"role": "user", "content": "carol: sup"},
        ], messages)

    def test_merged_user_turns_keep_image_parts_in_order(self):
        messages = _history_to_messages([
            {"type": "user_input", "content": [{"type": "text", "text": "alice: look"},
                                               {"type": "image", "data": "AAAA", "mime_type": "image/png"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "bob: nice"}]},
        ])

        self.assertEqual(1, len(messages))
        self.assertEqual(
            ["text", "image_url", "text", "text"],
            [part["type"] for part in messages[0]["content"]],
        )
        self.assertEqual("bob: nice", messages[0]["content"][-1]["text"])

if __name__ == "__main__":
    unittest.main()
