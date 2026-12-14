import asyncio
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import autonomy, prompts, vision
from src.autonomy import AutonomyManager, build_transcript, parse_decision
from src.response import ModelTurn, ToolCall, _tool_declarations, get_response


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


def no_answer():
    return SimpleNamespace(answers={"respond": SimpleNamespace(type="noul", noul=0.05, confidence=0.95)})


def yes(target="", confidence=0.9):
    return {"respond": True, "confidence": confidence, "reason": "asked the room", "target_message_id": target}


class AutonomyTimingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patches = [
            patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 0.05),
            patch.object(autonomy, "AUTONOMY_REPLY_MIN_CONFIDENCE", 0.7),
            patch.object(autonomy, "AUTONOMY_MAX_WAIT_SECONDS", 10),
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
        self.respond.assert_awaited_once_with(self.memory.messages[0], "join")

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

        self.respond.assert_awaited_once_with(self.memory.messages[-1], "join")

    async def test_named_target_is_answered(self):
        self.memory.messages.append(msg(2, "bob", "lol"))
        self.decide.return_value = yes("1")

        await self.manager.check(10)

        self.respond.assert_awaited_once_with(self.memory.messages[0], "join")

    async def test_skips_if_someone_posts_while_deciding(self):
        async def slow_decide(messages, kind=None, replying_to_bot=None):
            self.memory.messages.append(msg(3, "carol", "nvm found one"))
            return yes("1")

        self.manager.decide = slow_decide

        await self.manager.check(10)

        self.respond.assert_not_awaited()

    async def test_mention_reply_cancels_the_pending_window(self):
        self.manager.observe(self.memory.messages[0])
        self.manager.mention_reply_started(10)

        await self.settle()

        self.decide.assert_not_awaited()

    async def test_messages_during_a_mention_reply_get_no_window(self):
        self.manager.mention_reply_started(10)
        self.manager.observe(self.memory.messages[0])
        await asyncio.sleep(0.01)
        self.manager.mention_reply_finished(10)

        await self.settle()

        self.decide.assert_not_awaited()

    async def test_mention_reply_while_deciding_skips_the_reply(self):
        async def decide_while_mentioned(messages, kind=None, replying_to_bot=None):
            self.manager.mention_reply_started(10)
            self.manager.mention_reply_finished(10)
            return yes("1")

        self.manager.decide = decide_while_mentioned

        await self.manager.check(10)

        self.respond.assert_not_awaited()

    async def test_next_window_after_a_mention_reply_works(self):
        self.manager.mention_reply_started(10)
        self.manager.mention_reply_finished(10)
        await asyncio.sleep(0.01)
        self.manager.observe(self.memory.messages[0])

        await self.settle()

        self.respond.assert_awaited_once()

    async def test_mentions_in_other_channels_do_not_matter(self):
        self.manager.observe(self.memory.messages[0])
        self.manager.mention_reply_started(99)

        await self.settle()

        self.respond.assert_awaited_once()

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

    async def test_no_cooldown_between_autonomous_replies(self):
        await self.manager.check(10)
        await self.manager.check(10)

        self.assertEqual(2, self.decide.await_count)
        self.assertEqual(2, self.respond.await_count)


class ReplyCheckTests(unittest.IsolatedAsyncioTestCase):
    """The quicker check: someone talking to nabemono without an @-mention."""

    async def asyncSetUp(self):
        self.patches = [
            patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 0.15),
            patch.object(autonomy, "AUTONOMY_REPLY_FOLLOWUP_MESSAGES", 10),
            patch.object(autonomy, "AUTONOMY_MAX_WAIT_SECONDS", 10),
            patch.object(autonomy, "AUTONOMY_REPLY_MIN_CONFIDENCE", 0.8),
            patch.object(autonomy, "AUTONOMY_MIN_CONFIDENCE", 0.7),
            patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()
        reply_step = {"type": "assistant_message", "content": [{"type": "text", "text": "try ichiran"}]}
        self.in_conversation = [
            msg(1, "alice", "@nabemono ramen?", steps_dump=[reply_step]),
            msg(2, "alice", "where is it though"),
        ]
        self.respond = AsyncMock()
        self.calls = []

    async def asyncTearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def manager(self, messages, decisions):
        async def decide(messages_, kind, replying_to_bot):
            self.calls.append((kind, replying_to_bot))
            return decisions[kind]
        self.memory = FakeMemory(messages)
        manager = AutonomyManager(self.memory, self.respond, channel_ids={10}, decide_fn=decide)
        manager.note_bot_spoke(10)  # the reply check only runs after nabemono speaks
        return manager

    async def test_reply_check_answers_first_and_ends_the_window(self):
        manager = self.manager(self.in_conversation, {"reply": yes("2", 0.9), "join": yes("2", 0.9)})

        manager.observe(self.in_conversation[1])
        await asyncio.sleep(0.3)

        self.assertEqual(["reply"], [kind for kind, _ in self.calls])
        self.respond.assert_awaited_once_with(self.in_conversation[1], "reply")

    async def test_join_check_still_runs_when_reply_check_says_no(self):
        no = {"respond": False, "confidence": 0.9, "reason": "just a reaction", "target_message_id": ""}
        manager = self.manager(self.in_conversation, {"reply": no, "join": yes("2", 0.9)})

        manager.observe(self.in_conversation[1])
        await asyncio.sleep(0.3)

        self.assertEqual(["reply", "join"], [kind for kind, _ in self.calls])
        self.respond.assert_awaited_once_with(self.in_conversation[1], "join")

    async def test_reply_check_has_its_own_threshold(self):
        manager = self.manager(self.in_conversation, {"reply": yes("2", 0.75), "join": yes("2", 0.1)})

        manager.observe(self.in_conversation[1])
        await asyncio.sleep(0.3)

        self.respond.assert_not_awaited()

    async def test_reply_check_asks_gemini_on_every_follow_up(self):
        strangers = [msg(1, "alice", "anyone know a good ramen place?")]
        quiet = {"respond": False, "confidence": 0.1, "reason": "", "target_message_id": ""}
        manager = self.manager(strangers, {"reply": quiet, "join": quiet})

        manager.observe(strangers[0])
        await asyncio.sleep(0.3)

        self.assertEqual(["reply", "join"], [kind for kind, _ in self.calls])

    async def test_no_reply_check_until_nabemono_speaks(self):
        quiet = {"respond": False, "confidence": 0.1, "reason": "", "target_message_id": ""}
        self.memory = FakeMemory(self.in_conversation)

        async def decide(messages_, kind, replying_to_bot):
            self.calls.append((kind, replying_to_bot))
            return quiet

        manager = AutonomyManager(self.memory, self.respond, channel_ids={10}, decide_fn=decide)
        manager.observe(self.in_conversation[1])
        await asyncio.sleep(0.3)

        self.assertEqual(["join"], [kind for kind, _ in self.calls])

    async def test_naming_nabemono_brings_in_the_reply_check(self):
        named = [msg(1, "alice", "what does Nabemono think about ramen")]
        manager = self.manager(named, {"reply": yes("1", 0.9), "join": yes("1")})

        manager.observe(named[0])
        await asyncio.sleep(0.3)

        self.respond.assert_awaited_once_with(named[0], "reply")

    async def test_discord_reply_to_nabemono_is_marked_for_the_check(self):
        replied = [msg(7, "alice", "and the second place?")]
        manager = self.manager(replied, {"reply": yes("7", 0.9), "join": yes("7")})

        manager.observe(replied[0], replying_to_bot=True)
        await asyncio.sleep(0.3)

        kind, replying_to_bot = self.calls[0]
        self.assertEqual(("reply", frozenset({7})), (kind, replying_to_bot))
        self.respond.assert_awaited_once_with(replied[0], "reply")

    async def test_mention_reply_cancels_both_checks(self):
        manager = self.manager(self.in_conversation, {"reply": yes("2", 0.9), "join": yes("2", 0.9)})

        manager.observe(self.in_conversation[1])
        manager.mention_reply_started(10)
        manager.mention_reply_finished(10)
        await asyncio.sleep(0.3)

        self.assertEqual([], self.calls)


class FollowUpTests(unittest.IsolatedAsyncioTestCase):
    """After nabemono speaks, the next messages get the reply check right away."""

    async def asyncSetUp(self):
        self.patches = [
            patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 10),
            patch.object(autonomy, "AUTONOMY_MAX_WAIT_SECONDS", 100),
            patch.object(autonomy, "AUTONOMY_REPLY_MIN_CONFIDENCE", 0.7),
            patch.object(autonomy, "AUTONOMY_REPLY_FOLLOWUP_MESSAGES", 3),
            patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()
        self.memory = FakeMemory([])
        self.messages = self.memory.messages
        self.respond = AsyncMock()
        self.kinds = []
        self.decision = {"respond": False, "confidence": 0.1, "reason": "", "target_message_id": ""}

        async def decide(messages, kind, replying_to_bot):
            self.kinds.append(kind)
            return self.decision

        self.manager = AutonomyManager(self.memory, self.respond, channel_ids={10}, decide_fn=decide)

    async def asyncTearDown(self):
        for p in reversed(self.patches):
            p.stop()

    async def post(self, id, text="and?"):
        message = msg(id, "alice", text)
        self.messages.append(message)
        self.manager.observe(message)
        await asyncio.sleep(0.02)
        return message

    async def test_messages_after_a_mention_reply_are_checked_right_away(self):
        self.manager.mention_reply_started(10)
        self.manager.mention_reply_finished(10)
        self.decision = yes("1", 0.9)

        message = await self.post(1, "wait, which one?")

        self.assertEqual(["reply"], self.kinds)
        self.respond.assert_awaited_once_with(message, "reply")

    async def test_only_the_next_n_messages_are_immediate(self):
        self.manager.note_bot_spoke(10)

        for id in range(1, 5):
            await self.post(id)

        # 3 follow-ups get the reply check; the 4th gets none.
        self.assertEqual(["reply"] * 3, self.kinds)

    async def test_each_autonomous_reply_resets_the_count(self):
        self.manager.note_bot_spoke(10)
        await self.post(1)
        await self.post(2)
        self.decision = yes("3", 0.9)
        await self.post(3)  # last follow-up; nabemono replies, so the count starts over
        self.decision = {"respond": False, "confidence": 0.1, "reason": "", "target_message_id": ""}

        await self.post(4)

        self.assertEqual(["reply"] * 4, self.kinds)

    async def test_without_nabemono_speaking_messages_wait_for_quiet(self):
        await self.post(1)

        self.assertEqual([], self.kinds)

    async def test_busy_channel_checks_as_soon_as_it_is_free(self):
        self.manager.note_bot_spoke(10)
        self.manager._busy.add(10)

        with patch.object(autonomy, "BUSY_POLL_SECONDS", 0.01):
            await self.post(1)
            self.assertEqual([], self.kinds)
            self.manager._busy.discard(10)
            await asyncio.sleep(0.05)

        self.assertEqual(["reply"], self.kinds)

    async def test_after_the_follow_ups_only_the_join_check_runs(self):
        with patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 0.05):
            self.manager.note_bot_spoke(10)
            for id in range(1, 5):
                await self.post(id)
            self.kinds.clear()
            await self.post(5)
            await asyncio.sleep(0.1)

        self.assertEqual(["join"], self.kinds)

    async def test_clearing_memory_ends_the_follow_ups(self):
        self.manager.note_bot_spoke(10)
        await self.post(1)
        self.kinds.clear()

        self.manager.forget()
        await self.post(2)

        self.assertEqual([], self.kinds)

    async def test_clearing_memory_cancels_a_pending_reply_check(self):
        self.manager.note_bot_spoke(10)
        self.manager._busy.add(10)
        with patch.object(autonomy, "BUSY_POLL_SECONDS", 0.01):
            await self.post(1)
            self.manager.forget()
            self.manager._busy.discard(10)
            await asyncio.sleep(0.05)

        self.assertEqual([], self.kinds)

    async def test_zero_turns_follow_ups_off(self):
        with patch.object(autonomy, "AUTONOMY_REPLY_FOLLOWUP_MESSAGES", 0):
            self.manager.note_bot_spoke(10)
            await self.post(1)

        self.assertEqual([], self.kinds)


class DecisionTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_decision(self):
        result = SimpleNamespace(answers={
            "respond": SimpleNamespace(type="noul", noul=0.91, confidence=0.91),
            "target": SimpleNamespace(type="choice", choice="5", probabilities={"5": 0.8, "4": 0.2}, confidence=0.8),
        })
        self.assertEqual(
            {"respond": True, "confidence": 0.91, "reason": "p(yes)=0.91, target p=0.80", "target_message_id": "5"},
            parse_decision(result),
        )
        # REST-shaped dicts work too, and the target question is optional.
        self.assertEqual(
            {"respond": False, "confidence": 0.2, "reason": "p(yes)=0.20", "target_message_id": ""},
            parse_decision({"answers": {"respond": {"type": "noul", "noul": 0.2, "confidence": 0.8}}}),
        )
        self.assertIsNone(parse_decision(SimpleNamespace(answers={})))
        self.assertIsNone(parse_decision({"answers": {"respond": {"noul": "high"}}}))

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

    def test_prompts_live_in_the_prompts_folder(self):
        decision = prompts.load_autonomy_decision()
        note = prompts.load_autonomy_note()

        self.assertIn("Answer no when", decision)
        self.assertNotIn("{transcript}", decision)
        self.assertIn("{user}", note)
        self.assertTrue(note.startswith("Nobody mentioned you this time"))

    async def test_decision_prompt_is_read_from_disk_each_time(self):
        with (
            patch("src.autonomy.load_autonomy_decision", return_value="CUSTOM RULES"),
            patch("src.gemini.decide", new=AsyncMock(return_value=no_answer())) as ask,
        ):
            await autonomy.decide([msg(1, "alice", "lol")])

        self.assertEqual("CUSTOM RULES", ask.await_args.args[2]["respond"]["instructions"])

    async def test_each_check_uses_its_own_prompt_file(self):
        ask = AsyncMock(return_value=no_answer())
        with patch("src.gemini.decide", new=ask):
            await autonomy.decide([msg(1, "alice", "hey")], "reply")
            await autonomy.decide([msg(1, "alice", "hey")], "join")

        reply_prompt, join_prompt = (call.args[2]["respond"]["instructions"] for call in ask.await_args_list)
        self.assertIn("talking directly to nabemono", reply_prompt)
        self.assertIn("handled by a separate check", join_prompt)

    def test_transcript_marks_discord_replies_to_nabemono(self):
        with patch.object(vision, "RESPONSE_IMAGE_MODE", "describe"):
            transcript = build_transcript([msg(3, "bob", "yeah?")], replying_to_bot={3})

        self.assertEqual("[3] bob (replying to nabemono): yeah?", transcript)

    async def test_decide_asks_the_decisions_api(self):
        messages = [msg(1, "alice", "anyone know?"), msg(2, "bob", "lol")]
        with patch("src.gemini.decide", new=AsyncMock(return_value=no_answer())) as ask:
            decision = await autonomy.decide(messages)

        self.assertFalse(decision["respond"])
        model, input, questions = ask.await_args.args
        self.assertEqual(autonomy.GEMINI_DECISION_MODEL, model)
        self.assertIn("[1] alice: anyone know?\n[2] bob: lol", input)
        self.assertEqual("noul", questions["respond"]["type"])
        self.assertEqual("choice", questions["target"]["type"])
        self.assertEqual({"1": "", "2": ""}, questions["target"]["criteria"])

    async def test_one_message_skips_the_target_question(self):
        with patch("src.gemini.decide", new=AsyncMock(return_value=no_answer())) as ask:
            await autonomy.decide([msg(1, "alice", "hey")])

        self.assertNotIn("target", ask.await_args.args[2])

    async def test_target_options_are_capped_at_the_newest(self):
        messages = [msg(id, "alice", "hi") for id in range(1, 301)]
        with patch("src.gemini.decide", new=AsyncMock(return_value=no_answer())) as ask:
            await autonomy.decide(messages)

        options = list(ask.await_args.args[2]["target"]["criteria"])
        self.assertEqual(autonomy.MAX_TARGET_OPTIONS, len(options))
        self.assertEqual("300", options[-1])
        self.assertEqual("46", options[0])

    async def test_decide_attaches_target_probabilities_without_changing_parse_decision(self):
        result = SimpleNamespace(answers={
            "respond": SimpleNamespace(type="noul", noul=0.72, confidence=0.72),
            "target": SimpleNamespace(
                type="choice",
                choice="2",
                probabilities={"1": 0.25, "2": 0.75, "bad": "nan"},
                confidence=0.75,
            ),
        })
        with patch("src.gemini.decide", new=AsyncMock(return_value=result)):
            decision = await autonomy.decide([msg(1, "alice", "hey"), msg(2, "bob", "hi")])

        self.assertEqual({"1": 0.25, "2": 0.75}, decision["target_probabilities"])
        self.assertEqual(0.72, decision["confidence"])
        self.assertEqual("2", decision["target_message_id"])


class DecisionRecordingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patches = [
            patch.object(autonomy, "AUTONOMY_MIN_CONFIDENCE", 0.5),
            patch.object(autonomy, "AUTONOMY_REPLY_MIN_CONFIDENCE", 0.7),
            patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()
        self.messages = [msg(1, "alice", "anyone know?"), msg(2, "bob", "hm")]
        self.memory = FakeMemory(self.messages)

    async def asyncTearDown(self):
        for p in reversed(self.patches):
            p.stop()

    async def test_records_reply_stay_quiet_and_skipped_outcomes(self):
        recorded = []
        respond = AsyncMock()

        async def decide_reply(messages, kind, replying_to_bot):
            return {
                "respond": True,
                "confidence": 0.88,
                "reason": "p(yes)=0.88, target p=0.75",
                "target_message_id": "1",
                "target_probabilities": {"1": 0.75, "2": 0.25},
            }

        manager = AutonomyManager(
            self.memory, respond, channel_ids={10}, decide_fn=decide_reply, on_decision=recorded.append
        )
        await manager.check(10, kind=autonomy.JOIN)
        self.assertEqual(1, len(recorded))
        self.assertEqual("reply", recorded[0].outcome)
        self.assertTrue(recorded[0].acted)
        self.assertEqual(2, recorded[0].message_id)
        self.assertEqual(1, recorded[0].target_message_id)
        self.assertEqual(0.75, recorded[0].target_probability)
        self.assertEqual(0.25, recorded[0].message_target_probability)
        self.assertEqual(0.88, recorded[0].confidence)
        self.assertEqual(0.5, recorded[0].threshold)

        async def decide_quiet(messages, kind, replying_to_bot):
            return {
                "respond": False,
                "confidence": 0.31,
                "reason": "p(yes)=0.31",
                "target_message_id": "",
            }

        manager.decide = decide_quiet
        await manager.check(10, kind=autonomy.REPLY)
        self.assertEqual(2, len(recorded))
        self.assertEqual("stay quiet", recorded[1].outcome)
        self.assertFalse(recorded[1].acted)
        self.assertEqual(0.7, recorded[1].threshold)

        async def decide_mention(messages, kind, replying_to_bot):
            manager.mention_reply_started(10)
            manager.mention_reply_finished(10)
            return {
                "respond": True,
                "confidence": 0.9,
                "reason": "p(yes)=0.90",
                "target_message_id": "2",
            }

        manager.decide = decide_mention
        await manager.check(10, kind=autonomy.JOIN)
        self.assertEqual(3, len(recorded))
        self.assertEqual("skipped (mention)", recorded[2].outcome)
        self.assertFalse(recorded[2].acted)

        async def decide_moved_on(messages, kind, replying_to_bot):
            self.memory.messages.append(msg(3, "carol", "never mind"))
            return {
                "respond": True,
                "confidence": 0.85,
                "reason": "p(yes)=0.85",
                "target_message_id": "2",
            }

        manager.decide = decide_moved_on
        await manager.check(10, kind=autonomy.JOIN)
        self.assertEqual(4, len(recorded))
        self.assertEqual("skipped (moved on)", recorded[3].outcome)
        self.assertFalse(recorded[3].acted)
        self.assertEqual(2, recorded[3].message_id)

    async def test_skips_recording_on_error_or_none_and_survives_recorder_failure(self):
        recorded = []
        respond = AsyncMock()
        manager = AutonomyManager(
            self.memory,
            respond,
            channel_ids={10},
            decide_fn=AsyncMock(side_effect=RuntimeError("boom")),
            on_decision=recorded.append,
        )
        await manager.check(10)
        manager.decide = AsyncMock(return_value=None)
        await manager.check(10)
        self.assertEqual([], recorded)

        def broken_recorder(record):
            raise OSError("disk full")

        manager = AutonomyManager(
            self.memory,
            respond,
            channel_ids={10},
            decide_fn=AsyncMock(return_value=yes("2", 0.9)),
            on_decision=broken_recorder,
        )
        await manager.check(10)
        respond.assert_awaited_once_with(self.messages[1], "join")


class AutonomousReplyTests(unittest.IsolatedAsyncioTestCase):
    def test_tool_definitions_can_be_limited(self):
        names = [d.name for d in _tool_declarations({"web_search", "persona_search"})]

        self.assertEqual({"web_search", "persona_search"}, set(names))

    async def test_autonomous_reply_limits_tools_and_marks_the_prompt(self):
        call = ModelTurn(tool_calls=[
            ToolCall(
                id="c1",
                name="reminders",
                arguments={"action": "create", "reminder_message": "x", "seconds": 5},
            )
        ])
        done = ModelTurn(text="try ichiran.")
        request = AsyncMock(side_effect=[call, done])
        execute = AsyncMock(return_value="should not run")
        with (
            patch("src.prompts.load_system_prompt", return_value="static persona"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch("src.response._request_completion", new=request),
            patch("src.response.execute_tool_call", new=execute),
            patch("src.response.AUTONOMY_ALLOWED_TOOLS", {"web_search"}),
            patch("builtins.print"),
        ):
            output, analytics = await get_response(msg(1, "alice", "ramen?"), autonomous=True)

        self.assertEqual(["try ichiran"], output)
        self.assertEqual("join", analytics["autonomous"])
        system = request.await_args_list[0].args[0]
        history = request.await_args_list[0].args[1]
        turn_context = history[0]["content"][0]["text"]
        self.assertEqual("static persona", system)
        self.assertIn("Nobody mentioned you this time", turn_context)
        self.assertIn("alice's message", turn_context)
        self.assertEqual({"web_search"}, request.await_args_list[0].kwargs["allowed_tools"])
        execute.assert_not_awaited()
        self.assertIn("isn't available", analytics["tool_results"][0]["result"])

    async def test_reply_mode_keeps_all_tools_and_uses_reply_note(self):
        done = ModelTurn(text="sure.")
        request = AsyncMock(return_value=done)
        with (
            patch("src.prompts.load_system_prompt", return_value="static persona"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch("src.response._request_completion", new=request),
            patch("builtins.print"),
        ):
            _, analytics = await get_response(msg(1, "alice", "nabemono remind me"), autonomous="reply")

        self.assertEqual("reply", analytics["autonomous"])
        system = request.await_args.args[0]
        turn_context = request.await_args.args[1][0]["content"][0]["text"]
        self.assertEqual("static persona", system)
        self.assertIn("talking to you without @-mentioning you", turn_context)
        self.assertNotIn("Nobody mentioned you this time", turn_context)
        self.assertIsNone(request.await_args.kwargs["allowed_tools"])

    async def test_normal_reply_is_unrestricted_and_unmarked(self):
        done = ModelTurn(text="hi.")
        request = AsyncMock(return_value=done)
        with (
            patch("src.prompts.load_system_prompt", return_value="static persona"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch("src.response._request_completion", new=request),
            patch("builtins.print"),
        ):
            await get_response(msg(1, "alice", "hi"))

        turn_context = request.await_args.args[1][0]["content"][0]["text"]
        self.assertEqual("static persona", request.await_args.args[0])
        self.assertNotIn(prompts.load_autonomy_note().strip()[:20], turn_context)
        self.assertIsNone(request.await_args.kwargs["allowed_tools"])


if __name__ == "__main__":
    unittest.main()

