import asyncio
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import autonomy, prompts, vision
from src.autonomy import AutonomyManager, build_transcript, parse_decision
from src.response import _tool_definitions, get_response


def msg(id, name, content, channel_id=10, steps_dump=None):
    return SimpleNamespace(
        id=id, author=SimpleNamespace(id=id, name=name), channel=SimpleNamespace(id=channel_id),
        content=content, images=[], steps_dump=steps_dump or [], mentions=[], attachments=[],
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


class FakeMemory:
    def __init__(self, messages):
        self.messages = list(messages)

    def get_messages(self, channel_id, limit=None, exclude_last=False):
        return [m for m in self.messages if m.channel.id == channel_id]


def yes(target="", confidence=0.9):
    return {"respond": True, "confidence": confidence, "reason": "asked the room", "target_message_id": target}


class AutonomyTimingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patches = [
            patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 0.05),
            patch.object(autonomy, "AUTONOMY_MAX_WAIT_SECONDS", 10),
            patch.object(autonomy, "AUTONOMY_COOLDOWN_SECONDS", 60),
            patch.object(autonomy, "AUTONOMY_MIN_CONFIDENCE", 0.7),
            patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()
        self.memory = FakeMemory([msg(1, "alice", "anyone know a good ramen place?")])
        self.respond = AsyncMock()
        self.decide = AsyncMock(return_value=yes("1"))
        self.manager = AutonomyManager(self.memory, self.respond, channel_ids={10}, decide_fn=self.decide)

    async def asyncTearDown(self):
        for p in reversed(self.patches):
            p.stop()

    async def settle(self, seconds=0.15):
        await asyncio.sleep(seconds)

    async def test_decides_once_after_the_channel_goes_quiet(self):
        self.manager.observe(self.memory.messages[0])
        await asyncio.sleep(0.02)
        self.manager.observe(self.memory.messages[0])
        await asyncio.sleep(0.02)
        self.decide.assert_not_awaited()

        await self.settle()

        self.decide.assert_awaited_once()
        self.respond.assert_awaited_once_with(self.memory.messages[0])

    async def test_other_channels_are_ignored(self):
        self.manager.observe(msg(2, "bob", "hi", channel_id=99))
        await self.settle()

        self.decide.assert_not_awaited()

    async def test_low_confidence_or_no_stays_quiet(self):
        for decision in (yes(confidence=0.5), {"respond": False, "confidence": 0.95, "reason": "",
                                               "target_message_id": ""}):
            self.decide.return_value = decision
            await self.manager.check(10)

        self.respond.assert_not_awaited()

    async def test_unknown_target_falls_back_to_latest_message(self):
        self.memory.messages.append(msg(2, "bob", "seriously, anyone?"))
        self.decide.return_value = yes("does-not-exist")

        await self.manager.check(10)

        self.respond.assert_awaited_once_with(self.memory.messages[-1])

    async def test_named_target_is_answered(self):
        self.memory.messages.append(msg(2, "bob", "lol"))
        self.decide.return_value = yes("1")

        await self.manager.check(10)

        self.respond.assert_awaited_once_with(self.memory.messages[0])

    async def test_skips_if_someone_posts_while_deciding(self):
        async def slow_decide(messages):
            self.memory.messages.append(msg(3, "carol", "nvm found one"))
            return yes("1")

        self.manager.decide = slow_decide

        await self.manager.check(10)

        self.respond.assert_not_awaited()

    async def test_cooldown_after_nabemono_spoke(self):
        self.manager.note_spoke(10)

        await self.manager.check(10)

        self.decide.assert_not_awaited()

    async def test_reply_cancels_pending_check(self):
        self.manager.observe(self.memory.messages[0])
        self.manager.note_spoke(10)

        await self.settle()

        self.decide.assert_not_awaited()

    async def test_paused_does_nothing(self):
        self.manager.paused = True
        self.manager.observe(self.memory.messages[0])
        await self.manager.check(10)
        await self.settle()

        self.decide.assert_not_awaited()
        self.assertIn("paused", self.manager.status())

    async def test_busy_channel_still_checked_after_max_wait(self):
        with (
            patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 10),
            patch.object(autonomy, "AUTONOMY_MAX_WAIT_SECONDS", 0.05),
        ):
            for _ in range(3):
                self.manager.observe(self.memory.messages[0])
                await asyncio.sleep(0.01)
            await self.settle()

        self.decide.assert_awaited_once()

    async def test_decision_error_stays_quiet(self):
        self.decide.side_effect = RuntimeError("gemini down")

        await self.manager.check(10)

        self.respond.assert_not_awaited()

    async def test_unreadable_decision_stays_quiet(self):
        self.decide.return_value = None

        await self.manager.check(10)

        self.respond.assert_not_awaited()

    async def test_reply_failure_is_logged_not_raised(self):
        self.respond.side_effect = RuntimeError("discord send failed")

        await self.manager.check(10)

        self.respond.assert_awaited_once()

    async def test_autonomous_reply_starts_cooldown(self):
        await self.manager.check(10)
        await self.manager.check(10)

        self.assertEqual(1, self.decide.await_count)
        self.respond.assert_awaited_once()


class DecisionTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_decision(self):
        self.assertEqual(
            {"respond": True, "confidence": 1.0, "reason": "named", "target_message_id": "5"},
            parse_decision(json.dumps({"respond": True, "confidence": 3, "reason": "named", "target_message_id": 5})),
        )
        self.assertIsNone(parse_decision("not json"))
        self.assertIsNone(parse_decision(json.dumps({"respond": "yes", "confidence": 0.9})))
        self.assertIsNone(parse_decision(json.dumps({"respond": True, "confidence": "high"})))

    def test_transcript_has_ids_and_nabemonos_replies(self):
        messages = [
            msg(1, "alice", "hey  nabemono\nwhat's up", steps_dump=[
                {"type": "user_input", "content": [{"type": "text", "text": "alice: hey"}]},
                {"type": "assistant_message", "content": [{"type": "text", "text": "not much"}]},
            ]),
            msg(2, "bob", "cool"),
        ]
        with patch.object(vision, "RESPONSE_IMAGE_MODE", "describe"):
            transcript = build_transcript(messages)

        self.assertEqual(
            "[1] alice: hey nabemono what's up\n[reply] nabemono: not much\n[2] bob: cool", transcript)

    async def test_decide_asks_gemini_for_structured_json(self):
        reply = json.dumps({"respond": False, "confidence": 0.1, "reason": "small talk"})
        with patch("src.gemini.generate_text", new=AsyncMock(return_value=reply)) as generate:
            decision = await autonomy.decide([msg(1, "alice", "lol")])

        self.assertFalse(decision["respond"])
        args, kwargs = generate.await_args
        self.assertEqual(autonomy.GEMINI_DECISION_MODEL, args[0])
        self.assertIn("[1] alice: lol", args[1])
        self.assertIs(autonomy.DECISION_SCHEMA, kwargs["json_schema"])


class AutonomousReplyTests(unittest.IsolatedAsyncioTestCase):
    def test_tool_definitions_can_be_limited(self):
        names = [t["function"]["name"] for t in _tool_definitions({"web_search", "persona_search"})]

        self.assertEqual({"web_search", "persona_search"}, set(names))

    async def test_autonomous_reply_limits_tools_and_marks_the_prompt(self):
        call = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "reminder", "arguments": json.dumps({"reminder_message": "x", "seconds": 5})},
        }]}}], "usage": {}}
        done = {"choices": [{"message": {"role": "assistant", "content": "try ichiran."}}], "usage": {}}
        request = AsyncMock(side_effect=[call, done])
        execute = AsyncMock(return_value="should not run")
        with (
            patch("src.prompts.load_system_prompt", return_value="persona {affection} {time}"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch("src.response._request_completion", new=request),
            patch("src.response.execute_tool_call", new=execute),
            patch("src.response.AUTONOMY_ALLOWED_TOOLS", {"web_search"}),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(msg(1, "alice", "ramen?"), autonomous=True)

        self.assertEqual(["try ichiran"], output)
        self.assertTrue(analytics["autonomous"])
        system = request.await_args_list[0].args[0]
        self.assertIn("Nobody mentioned you this time", system)
        self.assertIn("alice's message", system)
        self.assertEqual({"web_search"}, request.await_args_list[0].kwargs["allowed_tools"])
        execute.assert_not_awaited()
        self.assertIn("isn't available", analytics["tool_results"][0]["result"])

    async def test_normal_reply_is_unrestricted_and_unmarked(self):
        done = {"choices": [{"message": {"role": "assistant", "content": "hi."}}], "usage": {}}
        request = AsyncMock(return_value=done)
        with (
            patch("src.prompts.load_system_prompt", return_value="persona {affection} {time}"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch("src.response._request_completion", new=request),
            patch("builtins.print"),
        ):
            await get_response(msg(1, "alice", "hi"))

        self.assertNotIn(prompts.AUTONOMY_NOTE.strip()[:20], request.await_args.args[0])
        self.assertIsNone(request.await_args.kwargs["allowed_tools"])


if __name__ == "__main__":
    unittest.main()
