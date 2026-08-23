import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.response import _openrouter_tools, _sanitize_step, get_response
from src.short_term_memory import MemoryManager


class SanitizeStepTests(unittest.TestCase):
    def test_drops_empty_summary_block_but_keeps_signature(self):
        step = {
            "signature": "abc==",
            "summary": [{"text": "", "type": "text"}],
            "type": "thought",
        }

        self.assertEqual(
            {"signature": "abc==", "type": "thought"},
            _sanitize_step(step),
        )

    def test_keeps_populated_blocks(self):
        step = {
            "content": [
                {"text": "", "type": "text"},
                {"text": "ok", "type": "text"},
                {"type": "image", "data": "..."},
            ],
            "type": "model_output",
        }

        self.assertEqual(
            [{"text": "ok", "type": "text"}, {"type": "image", "data": "..."}],
            _sanitize_step(step)["content"],
        )

    def test_leaves_unrelated_steps_untouched(self):
        step = {
            "arguments": {"query": "nabemono"},
            "id": "call_1",
            "name": "web_search",
            "type": "function_call",
        }

        self.assertEqual(step, _sanitize_step(step))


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

        openrouter_tools = _openrouter_tools()
        tool_names = [tool["function"]["name"] for tool in openrouter_tools]
        self.assertIn("reminder", tool_names)
        self.assertIn("web_search", tool_names)
        self.assertIn("visit_page", tool_names)
        self.assertIn("wikipedia_search", tool_names)
        self.assertIn("wikipedia_page", tool_names)


if __name__ == "__main__":
    unittest.main()
