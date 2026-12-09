import asyncio
import base64
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from google.genai import errors as genai_errors
from google.genai import types

from src import gemini
from src.response import (
    ModelTurn,
    ResponseError,
    ThoughtPart,
    ToolCall,
    _history_to_contents,
    _parse_response,
    _request_completion,
    _tool_declarations,
    get_response,
    reset_key_cooldowns,
)
from src.short_term_memory import MemoryManager


FALLBACK = "fallback reply"
PROMPT = ("system", [{"type": "user_input", "content": [{"type": "text", "text": "bushima: hi"}]}])


def fake_gemini_client(*side_effect):
    generate = AsyncMock(side_effect=list(side_effect))
    return (
        SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))),
        generate,
    )


def fake_gemini_response(
    parts,
    *,
    model_version="gemini-test",
    prompt_tokens=10,
    output_tokens=5,
    thought_tokens=0,
    tool_tokens=0,
    total_tokens=0,
    finish_reason="STOP",
):
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        thoughts_token_count=thought_tokens,
        tool_use_prompt_token_count=tool_tokens,
        total_token_count=total_tokens,
    )
    candidate = SimpleNamespace(
        content=SimpleNamespace(parts=parts),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(
        candidates=[candidate],
        usage_metadata=usage,
        model_version=model_version,
    )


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

    def make_turn(
        self,
        text="",
        tool_calls=None,
        thought=None,
        thought_signature=None,
        text_signature=None,
    ):
        thoughts = (
            [ThoughtPart(text=thought, signature=thought_signature)]
            if thought or thought_signature
            else []
        )
        return ModelTurn(
            text=text,
            text_signature=text_signature,
            thoughts=thoughts,
            tool_calls=tool_calls or [],
            model="test-model",
            input_tokens=10,
            output_tokens=5,
            thought_tokens=2,
            total_tokens=17,
        )

    async def test_executes_custom_tool_and_dumps_full_turn(self):
        message = self.make_message()
        memory = MemoryManager(max_messages=10)
        await memory.add_message(message)

        sig1 = base64.b64encode(b"sig-1").decode("ascii")
        sig2 = base64.b64encode(b"sig-2").decode("ascii")
        sig3 = base64.b64encode(b"sig-3").decode("ascii")

        first = self.make_turn(
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="reminder",
                    arguments={"seconds": 5, "reminder_message": "hi"},
                    thought_signature=sig1,
                )
            ],
            thought="I should create a reminder.",
            thought_signature=sig2,
        )
        second = self.make_turn(
            text="ok i'll remind you.",
            thought="The reminder was created.",
            text_signature=sig3,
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
        self.assertEqual(34, analytics["total_tokens"])
        self.assertEqual(4, analytics["thought_tokens"])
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
            [
                "user_input",
                "thought",
                "function_call",
                "function_result",
                "thought",
                "assistant_message",
            ],
            step_types,
        )
        self.assertEqual(sig2, stored.steps_dump[1]["signature"])
        self.assertEqual(sig1, stored.steps_dump[2]["thought_signature"])
        self.assertEqual("call_1", stored.steps_dump[3]["call_id"])
        self.assertEqual(
            "Reminder task created!",
            stored.steps_dump[3]["result"][0]["text"],
        )
        self.assertEqual(sig3, stored.steps_dump[5]["thought_signature"])

        declarations = _tool_declarations()
        tool_names = [decl.name for decl in declarations]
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

        first = self.make_turn(
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="interim_message",
                    arguments={"message": "let me search that up.."},
                )
            ],
            thought="I should tell them I'm looking it up.",
        )
        second = self.make_turn(
            text="spain won.",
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

        first = self.make_turn(
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="visit_page",
                    arguments={"url": "https://usc.edu/academic-calendar/"},
                )
            ],
        )
        second = self.make_turn(
            text="that page blocked me, let me try another source.",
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

        contents = _history_to_contents(followup_history)
        fr_content = next(
            c for c in contents
            if c.role == "user" and any(getattr(p, "function_response", None) for p in c.parts)
        )
        fr = fr_content.parts[0].function_response
        self.assertEqual("call_1", fr.id)
        self.assertEqual("visit_page", fr.name)
        self.assertEqual(result, fr.response)

    async def test_records_api_key_in_analytics_single_and_multi_round(self):
        message = self.make_message()

        single_turn = ModelTurn(text="one key.", api_key="GOOGLE_API_KEY")
        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(return_value=single_turn)),
            patch("builtins.print"),
        ):
            _, single_analytics = await get_response(message)

        self.assertEqual("GOOGLE_API_KEY", single_analytics["api_key"])

        round1 = ModelTurn(
            tool_calls=[ToolCall(id="c1", name="web_search", arguments={"query": "x"})],
            api_key="GOOGLE_API_KEY",
        )
        round2 = ModelTurn(
            tool_calls=[ToolCall(id="c2", name="web_search", arguments={"query": "y"})],
            api_key="GEMINI_RESPONSE_API_KEY",
        )
        round3 = ModelTurn(
            text="done.",
            api_key="GOOGLE_API_KEY",
        )
        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch(
                "src.response._request_completion",
                new=AsyncMock(side_effect=[round1, round2, round3]),
            ),
            patch("src.response.execute_tool_call", new=AsyncMock(return_value="ok")),
            patch("builtins.print"),
        ):
            _, multi_analytics = await get_response(message)

        self.assertEqual("GOOGLE_API_KEY, GEMINI_RESPONSE_API_KEY", multi_analytics["api_key"])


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
        output, analytics = await self.run_with(ResponseError("Gemini API 502: upstream"))

        self.assertEqual([FALLBACK], output)
        self.assertIn("Gemini API 502", analytics["error"])

    async def test_failure_does_not_store_a_partial_turn(self):
        memory = MemoryManager(max_messages=10)
        await memory.add_message(self.make_message())

        await self.run_with(ResponseError("boom"), memory=memory)

        self.assertEqual([], memory.get_messages(10)[0].steps_dump)

    async def test_empty_reply_returns_fallback(self):
        output, _ = await self.run_with([ModelTurn(text="")])

        self.assertEqual([FALLBACK], output)

    def tool_call_round(self, n):
        return ModelTurn(
            tool_calls=[ToolCall(id=f"c{n}", name="list_reminders", arguments={})]
        )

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
        types_list = [step["type"] for step in steps]
        self.assertEqual("user_input", types_list[0])
        self.assertEqual(8, types_list.count("function_call"))
        self.assertEqual(8, types_list.count("function_result"))
        self.assertEqual(
            {"type": "assistant_message", "content": [{"type": "text", "text": "out of tools."}]},
            steps[-1],
        )
        # Replayed on the next turn as well-formed Gemini Contents: every call
        # answered by its result, closed by the limit message.
        contents = _history_to_contents(steps)
        fr_count = sum(
            1
            for c in contents
            for p in c.parts
            if getattr(p, "function_response", None) is not None
        )
        self.assertEqual(8, fr_count)
        self.assertEqual("model", contents[-1].role)
        self.assertEqual("out of tools.", contents[-1].parts[-1].text)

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

        readonly_round = ModelTurn(
            tool_calls=[ToolCall(id="c1", name="web_search", arguments={"query": "rice"})]
        )
        committing_round = ModelTurn(
            tool_calls=[
                ToolCall(
                    id="c2",
                    name="reminders",
                    arguments={"action": "create", "reminder_message": "rice", "seconds": 60},
                )
            ]
        )
        final_round = ModelTurn(text="set.")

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

        tool_round = ModelTurn(
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="reminders",
                    arguments={"action": "create", "reminder_message": "x", "seconds": 300},
                )
            ]
        )
        final_round = ModelTurn(text="ok.")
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

        batch_round = ModelTurn(
            tool_calls=[
                ToolCall(id="c1", name="web_search", arguments={"query": "a"}),
                ToolCall(id="c2", name="persona_search", arguments={"query": "b"}),
            ]
        )
        final_round = ModelTurn(text="done.")

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=[batch_round, final_round])),
            patch("src.response.execute_tool_call", new=slow_execute),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(message, memory=memory)

        self.assertEqual(["done"], output)
        self.assertEqual(["result:c1", "result:c2"], [r["result"] for r in analytics["tool_results"]])

    async def test_parse_error_arguments_return_validation_error(self):
        message = self.make_message()
        bad_round = ModelTurn(
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="reminders",
                    arguments={},
                    parse_error="tool arguments must be a JSON object, got list",
                )
            ]
        )
        final_round = ModelTurn(text="fixed.")
        committed = []

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=[bad_round, final_round])),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(message, on_commit=lambda: committed.append(True))

        self.assertEqual(["fixed"], output)
        err_payload = json.loads(analytics["tool_results"][0]["result"])
        self.assertIn("JSON object", err_payload["error"])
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

        interim_round = ModelTurn(
            tool_calls=[
                ToolCall(id="c1", name="interim_message", arguments={"message": "hold on"})
            ]
        )

        with (
            patch("src.response.build_prompt", new=AsyncMock(return_value=PROMPT)),
            patch("src.response._request_completion", new=AsyncMock(side_effect=[interim_round, asyncio.CancelledError()])),
            patch("builtins.print"),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await get_response(message, on_commit=lambda: committed.append(True))

        self.assertEqual([], committed)
        sent.delete.assert_awaited_once()


class GeminiRequestTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        reset_key_cooldowns()

    def tearDown(self):
        reset_key_cooldowns()

    async def test_sends_model_system_instruction_tools_and_contents(self):
        client, generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="hello")], model_version="gemini-3.5-flash-lite")
        )
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("src.response.GEMINI_RESPONSE_MODEL", "gemini-3.5-flash-lite"),
            patch("src.response.GEMINI_THINKING_LEVEL", ""),
            patch("src.vision.RESPONSE_IMAGE_MODE", "describe"),
            patch("builtins.print"),
        ):
            turn = await _request_completion(
                "be nabemono",
                [{"type": "user_input", "content": [{"type": "text", "text": "bushima: hi\n[img1: a cat]"}]}],
            )

        self.assertEqual("hello", turn.text)
        kwargs = generate.await_args.kwargs
        self.assertEqual("gemini-3.5-flash-lite", kwargs["model"])
        self.assertEqual("be nabemono", kwargs["config"].system_instruction)
        self.assertTrue(kwargs["config"].automatic_function_calling.disable)
        self.assertTrue(kwargs["config"].thinking_config.include_thoughts)
        self.assertIsNone(kwargs["config"].thinking_config.thinking_level)
        self.assertEqual(types.FunctionCallingConfigMode.AUTO, kwargs["config"].tool_config.function_calling_config.mode)
        decl_names = [d.name for d in kwargs["config"].tools[0].function_declarations]
        self.assertIn("inspect_image", decl_names)
        self.assertIn("web_search", decl_names)
        self.assertEqual("user", kwargs["contents"][0].role)
        self.assertEqual("bushima: hi\n[img1: a cat]", kwargs["contents"][0].parts[0].text)

    async def test_thinking_level_sent_when_set_and_invalid_raises_response_error(self):
        client, generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="ok")]),
            fake_gemini_response([types.Part(text="ok2")]),
        )
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("builtins.print"),
        ):
            with patch("src.response.GEMINI_THINKING_LEVEL", "HIGH"):
                await _request_completion("s", [])
            with patch("src.response.GEMINI_THINKING_LEVEL", "MEDIUM"):
                await _request_completion("s", [])
            with patch("src.response.GEMINI_THINKING_LEVEL", "BOGUS"):
                with self.assertRaisesRegex(ResponseError, "GEMINI_THINKING_LEVEL"):
                    await _request_completion("s", [])

        self.assertEqual(types.ThinkingLevel.HIGH, generate.await_args_list[0].kwargs["config"].thinking_config.thinking_level)
        self.assertEqual(types.ThinkingLevel.MEDIUM, generate.await_args_list[1].kwargs["config"].thinking_config.thinking_level)

    async def test_empty_allowed_tools_omits_tools_and_tool_config(self):
        client, generate = fake_gemini_client(fake_gemini_response([types.Part(text="ok")]))
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("builtins.print"),
        ):
            await _request_completion("s", [], allowed_tools=set())

        config = generate.await_args.kwargs["config"]
        self.assertIsNone(config.tools)
        self.assertIsNone(config.tool_config)

    async def test_retries_on_503_and_429_and_honors_retry_after(self):
        err_503 = genai_errors.APIError(503, {"error": {"message": "overloaded"}})
        err_429 = genai_errors.APIError(
            429,
            {"error": {"message": "rate limited"}},
            response=SimpleNamespace(headers={"Retry-After": "1"}),
        )
        client, generate = fake_gemini_client(
            err_503,
            err_429,
            fake_gemini_response([types.Part(text="third try")]),
        )
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("src.response.RETRY_DEFAULT_SECONDS", 0),
            patch("src.response.asyncio.sleep", new=AsyncMock()) as sleep_mock,
            patch("builtins.print"),
        ):
            turn = await _request_completion("s", [])

        self.assertEqual("third try", turn.text)
        self.assertEqual(3, generate.await_count)
        self.assertEqual([0.0, 1.0], [call.args[0] for call in sleep_mock.await_args_list])

    async def test_gives_up_after_max_retries_on_503(self):
        err = genai_errors.APIError(503, {"error": {"message": "busy"}})
        client, generate = fake_gemini_client(err, err, err)
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("src.response.MAX_RETRIES", 2),
            patch("src.response.asyncio.sleep", new=AsyncMock()),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ResponseError, "Gemini API 503"):
                await _request_completion("s", [])

        self.assertEqual(3, generate.await_count)

    async def test_does_not_retry_non_retryable_api_error(self):
        err = genai_errors.APIError(400, {"error": {"message": "bad request"}})
        client, generate = fake_gemini_client(err)
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ResponseError, "Gemini API 400"):
                await _request_completion("s", [])

        self.assertEqual(1, generate.await_count)

    async def test_retries_on_connection_error(self):
        client, generate = fake_gemini_client(
            ConnectionError("reset"),
            fake_gemini_response([types.Part(text="recovered")]),
        )
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("src.response.RETRY_DEFAULT_SECONDS", 0),
            patch("src.response.asyncio.sleep", new=AsyncMock()),
            patch("builtins.print"),
        ):
            turn = await _request_completion("s", [])

        self.assertEqual("recovered", turn.text)
        self.assertEqual(2, generate.await_count)

    async def test_timeout_raises_response_error_without_retry(self):
        async def sleepy(**kwargs):
            await asyncio.sleep(1)

        client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=sleepy)))
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("src.response.RESPONSE_TIMEOUT", 0.05),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ResponseError, "TimeoutError"):
                await _request_completion("s", [])

    async def test_cancellation_propagates(self):
        client, _ = fake_gemini_client(asyncio.CancelledError())
        with (
            patch.object(gemini, "response_clients", return_value=[("GOOGLE_API_KEY", client)]),
            patch("builtins.print"),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await _request_completion("s", [])

    async def test_primary_success_does_not_call_fallback(self):
        primary, primary_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="primary ok")])
        )
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="fallback ok")])
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("builtins.print"),
        ):
            turn = await _request_completion("s", [])

        self.assertEqual("primary ok", turn.text)
        self.assertEqual("GOOGLE_API_KEY", turn.api_key)
        self.assertEqual(1, primary_generate.await_count)
        self.assertEqual(0, fallback_generate.await_count)

    async def test_falls_back_immediately_on_429_rate_limit(self):
        err_429 = genai_errors.APIError(429, {"error": {"message": "rate limited"}})
        primary, primary_generate = fake_gemini_client(err_429)
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="paid ok")])
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.asyncio.sleep", new=AsyncMock()) as sleep_mock,
            patch("builtins.print") as print_mock,
        ):
            turn = await _request_completion("s", [])

        self.assertEqual("paid ok", turn.text)
        self.assertEqual("GEMINI_RESPONSE_API_KEY", turn.api_key)
        self.assertEqual(1, primary_generate.await_count)
        self.assertEqual(1, fallback_generate.await_count)
        sleep_mock.assert_not_awaited()
        fallback_logs = [
            " ".join(str(arg) for arg in call.args)
            for call in print_mock.call_args_list
            if call.args and "[RESPONSE FALLBACK]" in str(call.args[0])
        ]
        self.assertEqual(1, len(fallback_logs))
        self.assertIn("GOOGLE_API_KEY", fallback_logs[0])
        self.assertIn("GEMINI_RESPONSE_API_KEY", fallback_logs[0])

    async def test_falls_back_immediately_on_503_high_traffic(self):
        err_503 = genai_errors.APIError(503, {"error": {"message": "high traffic"}})
        primary, primary_generate = fake_gemini_client(err_503)
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="fallback ok")])
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.asyncio.sleep", new=AsyncMock()) as sleep_mock,
            patch("builtins.print"),
        ):
            turn = await _request_completion("s", [])

        self.assertEqual("fallback ok", turn.text)
        self.assertEqual(1, primary_generate.await_count)
        self.assertEqual(1, fallback_generate.await_count)
        sleep_mock.assert_not_awaited()

    async def test_falls_back_immediately_on_other_errors(self):
        async def sleepy(**kwargs):
            await asyncio.Event().wait()

        sleepy_primary = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=sleepy))
        )
        empty_candidates_response = SimpleNamespace(
            candidates=[],
            prompt_feedback="SAFETY",
            usage_metadata=None,
            model_version="gemini-test",
        )
        error_cases = [
            ("api_400", genai_errors.APIError(400, {"error": {"message": "bad request"}})),
            ("api_403", genai_errors.APIError(403, {"error": {"message": "forbidden"}})),
            ("connection", ConnectionError("reset")),
            ("runtime", RuntimeError("unexpected")),
            ("empty_candidates", empty_candidates_response),
        ]

        for label, error_or_response in error_cases:
            with self.subTest(case=label):
                reset_key_cooldowns()
                primary, primary_generate = fake_gemini_client(error_or_response)
                fallback, fallback_generate = fake_gemini_client(
                    fake_gemini_response([types.Part(text=f"ok:{label}")])
                )
                with (
                    patch.object(
                        gemini,
                        "response_clients",
                        return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
                    ),
                    patch("src.response.asyncio.sleep", new=AsyncMock()) as sleep_mock,
                    patch("builtins.print"),
                ):
                    turn = await _request_completion("s", [])

                self.assertEqual(f"ok:{label}", turn.text)
                self.assertEqual(1, primary_generate.await_count)
                self.assertEqual(1, fallback_generate.await_count)
                sleep_mock.assert_not_awaited()

        with self.subTest(case="timeout"):
            reset_key_cooldowns()
            fallback, fallback_generate = fake_gemini_client(
                fake_gemini_response([types.Part(text="ok:timeout")])
            )
            with (
                patch.object(
                    gemini,
                    "response_clients",
                    return_value=[("GOOGLE_API_KEY", sleepy_primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
                ),
                patch("src.response.RESPONSE_TIMEOUT", 0.05),
                patch("src.response.asyncio.sleep", new=AsyncMock()) as sleep_mock,
                patch("builtins.print"),
            ):
                turn = await _request_completion("s", [])

            self.assertEqual("ok:timeout", turn.text)
            self.assertEqual(1, fallback_generate.await_count)
            sleep_mock.assert_not_awaited()

    async def test_fallback_retries_transient_error_and_succeeds(self):
        err_429 = genai_errors.APIError(429, {"error": {"message": "rate limited"}})
        err_503 = genai_errors.APIError(503, {"error": {"message": "busy"}})
        primary, primary_generate = fake_gemini_client(err_429)
        fallback, fallback_generate = fake_gemini_client(
            err_503,
            fake_gemini_response([types.Part(text="recovered on fallback")]),
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.RETRY_DEFAULT_SECONDS", 1),
            patch("src.response.asyncio.sleep", new=AsyncMock()) as sleep_mock,
            patch("builtins.print"),
        ):
            turn = await _request_completion("s", [])

        self.assertEqual("recovered on fallback", turn.text)
        self.assertEqual(1, primary_generate.await_count)
        self.assertEqual(2, fallback_generate.await_count)
        self.assertEqual([1.0], [call.args[0] for call in sleep_mock.await_args_list])

    async def test_fallback_raises_after_exhausting_retries(self):
        err_429 = genai_errors.APIError(429, {"error": {"message": "rate limited"}})
        err_503 = genai_errors.APIError(503, {"error": {"message": "busy"}})
        primary, primary_generate = fake_gemini_client(err_429)
        fallback, fallback_generate = fake_gemini_client(err_503, err_503, err_503)
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.MAX_RETRIES", 2),
            patch("src.response.asyncio.sleep", new=AsyncMock()),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ResponseError, "Gemini API 503"):
                await _request_completion("s", [])

        self.assertEqual(1, primary_generate.await_count)
        self.assertEqual(3, fallback_generate.await_count)

    async def test_cancellation_on_primary_propagates_without_calling_fallback(self):
        primary, primary_generate = fake_gemini_client(asyncio.CancelledError())
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="should not run")])
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("builtins.print"),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await _request_completion("s", [])

        self.assertEqual(1, primary_generate.await_count)
        self.assertEqual(0, fallback_generate.await_count)

    async def test_primary_cooldown_skips_primary_and_probes_after_expiry(self):
        now = 1000.0
        err_503 = genai_errors.APIError(503, {"error": {"message": "high demand"}})
        primary, primary_generate = fake_gemini_client(
            err_503,
            fake_gemini_response([types.Part(text="primary recovered")]),
            fake_gemini_response([types.Part(text="primary steady")]),
        )
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="fallback 1")]),
            fake_gemini_response([types.Part(text="fallback 2")]),
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.RESPONSE_PRIMARY_COOLDOWN_SECONDS", 300.0),
            patch("src.response.time.monotonic", side_effect=lambda: now),
            patch("builtins.print"),
        ):
            # First call fails on primary -> falls back and starts 300s cooldown.
            turn1 = await _request_completion("s", [])
            self.assertEqual("fallback 1", turn1.text)
            self.assertEqual("GEMINI_RESPONSE_API_KEY", turn1.api_key)
            self.assertEqual(1, primary_generate.await_count)
            self.assertEqual(1, fallback_generate.await_count)

            # Within 5 minutes -> skips primary completely and goes straight to fallback.
            now = 1200.0
            turn2 = await _request_completion("s", [])
            self.assertEqual("fallback 2", turn2.text)
            self.assertEqual("GEMINI_RESPONSE_API_KEY", turn2.api_key)
            self.assertEqual(1, primary_generate.await_count)
            self.assertEqual(2, fallback_generate.await_count)

            # After 5 minutes -> probes primary again; succeeds and stays on primary.
            now = 1300.0
            turn3 = await _request_completion("s", [])
            self.assertEqual("primary recovered", turn3.text)
            self.assertEqual("GOOGLE_API_KEY", turn3.api_key)
            self.assertEqual(2, primary_generate.await_count)
            self.assertEqual(2, fallback_generate.await_count)

            turn4 = await _request_completion("s", [])
            self.assertEqual("primary steady", turn4.text)
            self.assertEqual("GOOGLE_API_KEY", turn4.api_key)
            self.assertEqual(3, primary_generate.await_count)
            self.assertEqual(2, fallback_generate.await_count)

    async def test_primary_cooldown_rearms_if_probe_fails_again(self):
        now = 1000.0
        err_503 = genai_errors.APIError(503, {"error": {"message": "high demand"}})
        primary, primary_generate = fake_gemini_client(err_503, err_503)
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="fallback 1")]),
            fake_gemini_response([types.Part(text="fallback 2")]),
            fake_gemini_response([types.Part(text="fallback 3")]),
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.RESPONSE_PRIMARY_COOLDOWN_SECONDS", 300.0),
            patch("src.response.time.monotonic", side_effect=lambda: now),
            patch("builtins.print"),
        ):
            await _request_completion("s", [])
            self.assertEqual(1, primary_generate.await_count)

            # Probe after cooldown expires -> fails again, re-arms cooldown.
            now = 1300.0
            turn2 = await _request_completion("s", [])
            self.assertEqual("fallback 2", turn2.text)
            self.assertEqual(2, primary_generate.await_count)

            # Subsequent call within new 5-minute window skips primary again.
            now = 1500.0
            turn3 = await _request_completion("s", [])
            self.assertEqual("fallback 3", turn3.text)
            self.assertEqual(2, primary_generate.await_count)
            self.assertEqual(3, fallback_generate.await_count)

    async def test_primary_cooldown_disabled_when_zero(self):
        err_503 = genai_errors.APIError(503, {"error": {"message": "high demand"}})
        primary, primary_generate = fake_gemini_client(
            err_503,
            fake_gemini_response([types.Part(text="primary ok")]),
        )
        fallback, fallback_generate = fake_gemini_client(
            fake_gemini_response([types.Part(text="fallback ok")]),
        )
        with (
            patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ),
            patch("src.response.RESPONSE_PRIMARY_COOLDOWN_SECONDS", 0.0),
            patch("builtins.print"),
        ):
            turn1 = await _request_completion("s", [])
            turn2 = await _request_completion("s", [])

        self.assertEqual("fallback ok", turn1.text)
        self.assertEqual("primary ok", turn2.text)
        self.assertEqual(2, primary_generate.await_count)
        self.assertEqual(1, fallback_generate.await_count)

    async def test_cooldown_never_skips_sole_client(self):
        now = 1000.0
        err_503 = genai_errors.APIError(503, {"error": {"message": "high demand"}})
        primary, primary_generate = fake_gemini_client(
            err_503,
            fake_gemini_response([types.Part(text="only client ok")]),
        )
        fallback, _ = fake_gemini_client(
            fake_gemini_response([types.Part(text="fallback ok")]),
        )
        with (
            patch("src.response.RESPONSE_PRIMARY_COOLDOWN_SECONDS", 300.0),
            patch("src.response.time.monotonic", side_effect=lambda: now),
            patch("builtins.print"),
        ):
            with patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary), ("GEMINI_RESPONSE_API_KEY", fallback)],
            ):
                await _request_completion("s", [])

            # Even while GOOGLE_API_KEY is cooling down, if it's the only client it must still be used.
            now = 1010.0
            with patch.object(
                gemini,
                "response_clients",
                return_value=[("GOOGLE_API_KEY", primary)],
            ):
                turn = await _request_completion("s", [])

        self.assertEqual("only client ok", turn.text)
        self.assertEqual(2, primary_generate.await_count)


class GeminiClientKeyTests(unittest.TestCase):
    def test_uses_google_key_first_and_response_key_as_fallback(self):
        with (
            patch.object(gemini, "_client", None),
            patch.object(gemini, "_response_client", None),
            patch.object(gemini, "GOOGLE_API_KEY", "general-key"),
            patch.object(gemini, "GEMINI_RESPONSE_API_KEY", "response-key"),
            patch("google.genai.Client", side_effect=lambda api_key: SimpleNamespace(api_key=api_key)) as client_cls,
        ):
            general = gemini.client()
            resp = gemini.response_client()
            fallback = gemini.response_fallback_client()
            clients = gemini.response_clients()
            clients_again = gemini.response_clients()

        self.assertIs(general, resp)
        self.assertIsNot(general, fallback)
        self.assertEqual("general-key", general.api_key)
        self.assertEqual("response-key", fallback.api_key)
        self.assertEqual([("GOOGLE_API_KEY", general), ("GEMINI_RESPONSE_API_KEY", fallback)], clients)
        self.assertEqual(clients, clients_again)
        self.assertEqual(2, client_cls.call_count)

    def test_uses_only_google_key_when_response_key_unset(self):
        with (
            patch.object(gemini, "_client", None),
            patch.object(gemini, "_response_client", None),
            patch.object(gemini, "GOOGLE_API_KEY", "general-key"),
            patch.object(gemini, "GEMINI_RESPONSE_API_KEY", None),
            patch("google.genai.Client", side_effect=lambda api_key: SimpleNamespace(api_key=api_key)) as client_cls,
        ):
            general = gemini.client()
            resp = gemini.response_client()
            fallback = gemini.response_fallback_client()
            clients = gemini.response_clients()

        self.assertIs(general, resp)
        self.assertIsNone(fallback)
        self.assertEqual([("GOOGLE_API_KEY", general)], clients)
        self.assertEqual(1, client_cls.call_count)

    def test_deduplicates_when_both_keys_match(self):
        with (
            patch.object(gemini, "_client", None),
            patch.object(gemini, "_response_client", None),
            patch.object(gemini, "GOOGLE_API_KEY", " same-key "),
            patch.object(gemini, "GEMINI_RESPONSE_API_KEY", "same-key"),
            patch("google.genai.Client", side_effect=lambda api_key: SimpleNamespace(api_key=api_key)) as client_cls,
        ):
            general = gemini.client()
            fallback = gemini.response_fallback_client()
            clients = gemini.response_clients()

        self.assertIsNone(fallback)
        self.assertEqual([("GOOGLE_API_KEY", general)], clients)
        self.assertEqual(1, client_cls.call_count)

    def test_uses_response_key_directly_when_google_key_unset_or_blank(self):
        with (
            patch.object(gemini, "_client", None),
            patch.object(gemini, "_response_client", None),
            patch.object(gemini, "GOOGLE_API_KEY", "  "),
            patch.object(gemini, "GEMINI_RESPONSE_API_KEY", "response-key"),
            patch("google.genai.Client", side_effect=lambda api_key: SimpleNamespace(api_key=api_key)) as client_cls,
        ):
            resp = gemini.response_client()
            fallback = gemini.response_fallback_client()
            clients = gemini.response_clients()

        self.assertEqual("response-key", resp.api_key)
        self.assertIsNone(fallback)
        self.assertEqual([("GEMINI_RESPONSE_API_KEY", resp)], clients)
        self.assertEqual(1, client_cls.call_count)


class ResponseParsingTests(unittest.TestCase):
    def test_parses_thoughts_tool_calls_text_signatures_and_tokens(self):
        parts = [
            types.Part(thought=True, text="thinking step", thought_signature=b"tsig"),
            types.Part(
                function_call=types.FunctionCall(name="web_search", args={"query": "ramen"}),
                thought_signature=b"fsig",
            ),
            types.Part(text="here you go", thought_signature=b"asig"),
        ]
        response = fake_gemini_response(
            parts,
            model_version="gemini-3.5-flash",
            prompt_tokens=100,
            output_tokens=20,
            thought_tokens=15,
            tool_tokens=8,
            total_tokens=143,
            finish_reason="STOP",
        )

        turn = _parse_response(response, "fallback-model")

        self.assertEqual("gemini-3.5-flash", turn.model)
        self.assertEqual(100, turn.input_tokens)
        self.assertEqual(20, turn.output_tokens)
        self.assertEqual(15, turn.thought_tokens)
        self.assertEqual(8, turn.tool_tokens)
        self.assertEqual(143, turn.total_tokens)
        self.assertEqual("STOP", turn.finish_reason)

        self.assertEqual(1, len(turn.thoughts))
        self.assertEqual("thinking step", turn.thoughts[0].text)
        self.assertEqual(base64.b64encode(b"tsig").decode("ascii"), turn.thoughts[0].signature)

        self.assertEqual(1, len(turn.tool_calls))
        self.assertIsNone(turn.tool_calls[0].id)
        self.assertEqual("web_search", turn.tool_calls[0].name)
        self.assertEqual({"query": "ramen"}, turn.tool_calls[0].arguments)
        self.assertEqual(base64.b64encode(b"fsig").decode("ascii"), turn.tool_calls[0].thought_signature)
        self.assertIsNone(turn.tool_calls[0].parse_error)

        self.assertEqual("here you go", turn.text)
        self.assertEqual(base64.b64encode(b"asig").decode("ascii"), turn.text_signature)

    def test_non_mapping_tool_args_sets_parse_error(self):
        fc = SimpleNamespace(id="c1", name="reminders", args=["not", "a", "dict"])
        part = SimpleNamespace(thought=False, thought_signature=None, function_call=fc, text=None)
        response = fake_gemini_response([part])

        turn = _parse_response(response, "gemini-test")

        self.assertEqual({}, turn.tool_calls[0].arguments)
        self.assertIn("JSON object", turn.tool_calls[0].parse_error)

    def test_missing_candidates_raises_response_error_with_feedback(self):
        response = SimpleNamespace(
            candidates=[],
            prompt_feedback="SAFETY",
            usage_metadata=None,
            model_version="gemini-test",
        )

        with self.assertRaisesRegex(ResponseError, "SAFETY"):
            _parse_response(response, "gemini-test")


class HistoryConversionTests(unittest.TestCase):
    def test_tool_round_trip_with_thoughts_and_signatures(self):
        sig_thought = base64.b64encode(b"sig-t").decode("ascii")
        sig_fc = base64.b64encode(b"sig-fc").decode("ascii")
        sig_msg = base64.b64encode(b"sig-msg").decode("ascii")

        contents = _history_to_contents([
            {"type": "user_input", "content": [{"type": "text", "text": "hi"}]},
            {"type": "thought", "summary": [{"type": "text", "text": ""}], "signature": sig_thought},
            {
                "type": "function_call",
                "name": "web_search",
                "arguments": {"query": "x"},
                "thought_signature": sig_fc,
            },
            {
                "type": "function_result",
                "name": "web_search",
                "result": [{"type": "text", "text": "found"}],
            },
            {
                "type": "assistant_message",
                "content": [{"type": "text", "text": "done"}],
                "thought_signature": sig_msg,
            },
        ])

        self.assertEqual(4, len(contents))
        self.assertEqual("user", contents[0].role)
        self.assertEqual("hi", contents[0].parts[0].text)

        self.assertEqual("model", contents[1].role)
        self.assertTrue(contents[1].parts[0].thought)
        self.assertIsNone(contents[1].parts[0].text)
        self.assertEqual(b"sig-t", contents[1].parts[0].thought_signature)
        self.assertEqual("web_search", contents[1].parts[1].function_call.name)
        self.assertIsNone(contents[1].parts[1].function_call.id)
        self.assertEqual(b"sig-fc", contents[1].parts[1].thought_signature)

        self.assertEqual("user", contents[2].role)
        self.assertEqual({"result": "found"}, contents[2].parts[0].function_response.response)
        self.assertIsNone(contents[2].parts[0].function_response.id)

        self.assertEqual("model", contents[3].role)
        self.assertEqual("done", contents[3].parts[0].text)
        self.assertEqual(b"sig-msg", contents[3].parts[0].thought_signature)

    def test_function_result_json_dict_is_unwrapped(self):
        contents = _history_to_contents([
            {
                "type": "function_result",
                "name": "calculate",
                "call_id": "c1",
                "result": [{"type": "text", "text": json.dumps({"result": 4})}],
            }
        ])

        fr = contents[0].parts[0].function_response
        self.assertEqual("c1", fr.id)
        self.assertEqual({"result": 4}, fr.response)

    def test_consecutive_user_turns_merge_into_one_user_content(self):
        contents = _history_to_contents([
            {"type": "user_input", "content": [{"type": "text", "text": "alice: hi"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "bob: yo"}]},
            {"type": "assistant_message", "content": [{"type": "text", "text": "hey"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "carol: sup"}]},
        ])

        self.assertEqual(3, len(contents))
        self.assertEqual("user", contents[0].role)
        self.assertEqual(1, len(contents[0].parts))
        self.assertEqual("alice: hi\nbob: yo", contents[0].parts[0].text)
        self.assertEqual("model", contents[1].role)
        self.assertEqual("hey", contents[1].parts[0].text)
        self.assertEqual("user", contents[2].role)
        self.assertEqual("carol: sup", contents[2].parts[0].text)

    def test_merged_user_turns_keep_image_parts_in_order(self):
        img_data = base64.b64encode(b"img-bytes").decode("ascii")
        contents = _history_to_contents([
            {
                "type": "user_input",
                "content": [
                    {"type": "text", "text": "alice: look"},
                    {"type": "image", "data": img_data, "mime_type": "image/png"},
                ],
            },
            {"type": "user_input", "content": [{"type": "text", "text": "bob: nice"}]},
        ])

        self.assertEqual(1, len(contents))
        parts = contents[0].parts
        self.assertEqual(3, len(parts))
        self.assertEqual("alice: look", parts[0].text)
        self.assertEqual(b"img-bytes", parts[1].inline_data.data)
        self.assertEqual("\nbob: nice", parts[2].text)

    def test_function_result_stays_separate_from_following_user_input(self):
        contents = _history_to_contents([
            {"type": "function_call", "id": "c1", "name": "web_search", "arguments": {"query": "x"}},
            {"type": "function_result", "id": "unused", "call_id": "c1", "name": "web_search", "result": [{"type": "text", "text": "ok"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "alice: thanks"}]},
        ])

        self.assertEqual(3, len(contents))
        self.assertEqual("model", contents[0].role)
        self.assertEqual("user", contents[1].role)
        self.assertIsNotNone(contents[1].parts[0].function_response)
        self.assertEqual("user", contents[2].role)
        self.assertEqual("alice: thanks", contents[2].parts[0].text)


if __name__ == "__main__":
    unittest.main()
