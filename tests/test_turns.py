import asyncio
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import prompts, turns
from src.turns import TurnCoordinator, decide_interrupt, parse_interrupt_decision


def msg(id, name, content, *, author_id=None, channel_id=10, steps_dump=None):
    return SimpleNamespace(
        id=id,
        author=SimpleNamespace(id=id if author_id is None else author_id, name=name),
        channel=SimpleNamespace(id=channel_id),
        content=content,
        images=[],
        steps_dump=steps_dump or [],
        mentions=[],
        attachments=[],
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


class FakeMemory:
    def __init__(self, messages=None):
        self.messages = list(messages or [])

    def add(self, message):
        self.messages.append(message)
        return message

    def get_messages(self, channel_id, limit=None, exclude_last=False):
        return [m for m in self.messages if m.channel.id == channel_id]


def decision(interrupt, confidence=0.95):
    return {"interrupt": interrupt, "confidence": confidence, "reason": f"p(yes)={confidence:.2f}"}


class InterruptDecisionTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_interrupt_decision(self):
        sdk = SimpleNamespace(answers={"interrupt": SimpleNamespace(type="noul", noul=0.88)})
        self.assertEqual(
            {"interrupt": True, "confidence": 0.88, "reason": "p(yes)=0.88"},
            parse_interrupt_decision(sdk),
        )
        raw = {"answers": {"interrupt": {"type": "noul", "noul": 0.12}}}
        self.assertEqual(
            {"interrupt": False, "confidence": 0.12, "reason": "p(yes)=0.12"},
            parse_interrupt_decision(raw),
        )
        self.assertIsNone(parse_interrupt_decision(SimpleNamespace(answers={})))
        self.assertIsNone(parse_interrupt_decision({"answers": {"interrupt": {"noul": "bad"}}}))

    def test_interrupt_prompt_lives_in_prompts_folder(self):
        prompt = prompts.load_interrupt_check()
        self.assertIn("Answer yes when", prompt)
        self.assertIn("Answer no when", prompt)

    async def test_decide_interrupt_calls_gemini_decisions_api(self):
        m1 = msg(1, "alice", "<@9> what do you think about Citrus?", author_id=1)
        m1.mentions = [SimpleNamespace(id=9, name="nabemono")]
        m2 = msg(2, "bob", "she means the anime", author_id=2)
        m2.reply_context = 'replying to alice: "<@9> what do you think about Citrus?"'
        api_result = SimpleNamespace(answers={"interrupt": SimpleNamespace(type="noul", noul=0.92)})

        with patch("src.gemini.decide", new=AsyncMock(return_value=api_result)) as ask:
            result = await decide_interrupt([m1, m2], [m1], m2)

        self.assertEqual({"interrupt": True, "confidence": 0.92, "reason": "p(yes)=0.92"}, result)
        model, input_text, questions = ask.await_args.args
        self.assertEqual(turns.GEMINI_DECISION_MODEL, model)
        self.assertIn("[1] alice: @nabemono what do you think about Citrus?", input_text)
        self.assertIn(
            '[2] bob (replying to alice: "<@9> what do you think about Citrus?"): she means the anime',
            input_text,
        )
        self.assertIn("nabemono is currently answering", input_text)
        self.assertEqual("noul", questions["interrupt"]["type"])
        self.assertIn("AI assistant", questions["interrupt"]["instructions"])
        self.assertIn("Answer yes when", questions["interrupt"]["instructions"])


class TurnCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patches = [
            patch.object(turns, "TURN_INTERRUPT_SETTLE_SECONDS", 0.05),
            patch.object(turns, "TURN_INTERRUPT_MAX_SETTLE_SECONDS", 0.3),
            patch.object(turns, "TURN_MAX_INTERRUPTIONS", 3),
            patch.object(turns, "TURN_INTERRUPT_SAME_AUTHOR_MENTION_CONFIDENCE", 0.55),
            patch.object(turns, "TURN_INTERRUPT_SAME_AUTHOR_CONFIDENCE", 0.7),
            patch.object(turns, "TURN_INTERRUPT_OTHER_AUTHOR_CONFIDENCE", 0.85),
            patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()
        self.memory = FakeMemory()
        self.coordinators = []

    async def asyncTearDown(self):
        for coord in self.coordinators:
            await coord.close()
        for p in reversed(self.patches):
            p.stop()

    def make_coordinator(self, respond, decide_fn=None, on_started=None, on_finished=None):
        coord = TurnCoordinator(
            self.memory,
            respond,
            decide_fn=decide_fn or AsyncMock(return_value=decision(False, 0.1)),
            on_mention_started=on_started,
            on_mention_finished=on_finished,
        )
        self.coordinators.append(coord)
        return coord

    async def test_unrelated_rapid_mentions_run_sequentially_and_independently(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono how do i cook rice", author_id=1))
        m2 = self.memory.add(msg(2, "alice", "@nabemono who is the president", author_id=1))

        first_started = asyncio.Event()
        release_first = asyncio.Event()
        both_done = asyncio.Event()
        completed = []
        mention_events = []

        async def respond(ctx):
            if ctx.owner_message.id == 1:
                first_started.set()
                await release_first.wait()
            ctx.mark_committed()
            completed.append((ctx.owner_message.id, ctx.anchor_message.id, set(ctx.exclude_message_ids)))
            if len(completed) == 2:
                both_done.set()

        coord = self.make_coordinator(
            respond,
            decide_fn=AsyncMock(return_value=decision(False, 0.1)),
            on_started=lambda cid: mention_events.append(("start", cid)),
            on_finished=lambda cid: mention_events.append(("finish", cid)),
        )

        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        coord.submit_message(m2, mentioned=True)
        await asyncio.sleep(0.02)  # let interrupt check complete and enqueue m2

        self.assertEqual([], completed)
        release_first.set()
        await asyncio.wait_for(both_done.wait(), timeout=1.0)
        await asyncio.sleep(0.01)

        self.assertEqual([(1, 1, set()), (2, 2, set())], completed)
        self.assertEqual([("start", 10), ("finish", 10)], mention_events)

    async def test_same_author_correction_without_mention_cancels_and_restarts(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono what do you think about Citrus?", author_id=1))
        m2 = msg(2, "alice", "the anime, i mean", author_id=1)

        first_started = asyncio.Event()
        done = asyncio.Event()
        cancelled = []
        completed = []

        async def respond(ctx):
            if ctx.anchor_message.id == 1:
                first_started.set()
                try:
                    await asyncio.sleep(5)
                except asyncio.CancelledError:
                    cancelled.append(ctx.anchor_message.id)
                    raise
            ctx.mark_committed()
            completed.append((ctx.owner_message.id, ctx.anchor_message.id))
            done.set()

        coord = self.make_coordinator(
            respond,
            decide_fn=AsyncMock(return_value=decision(True, 0.9)),
        )

        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        self.memory.add(m2)
        coord.submit_message(m2, mentioned=False)

        await asyncio.wait_for(done.wait(), timeout=1.0)
        self.assertEqual([1], cancelled)
        self.assertEqual([(1, 2)], completed)

    async def test_other_author_clarification_keeps_owner_and_uses_higher_threshold(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono when does the new episode drop?", author_id=1))
        m2 = msg(2, "bob", "lol maybe soon", author_id=2)
        m3 = msg(3, "bob", "she means episode 12 of frieren", author_id=2)

        first_started = asyncio.Event()
        done = asyncio.Event()
        completed = []

        async def decide(messages, active, new_message):
            if new_message.id == 2:
                # Above same-author threshold (0.7) but below other-author threshold (0.85).
                return decision(True, 0.80)
            return decision(True, 0.92)

        async def respond(ctx):
            if ctx.anchor_message.id == 1:
                first_started.set()
                await asyncio.sleep(5)
            ctx.mark_committed()
            completed.append((ctx.owner_message.author.name, ctx.owner_message.id, ctx.anchor_message.id))
            done.set()

        coord = self.make_coordinator(respond, decide_fn=decide)

        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        self.memory.add(m2)
        coord.submit_message(m2, mentioned=False)
        await asyncio.sleep(0.02)
        # m2 should NOT have cancelled m1.
        self.assertEqual([], completed)
        self.assertTrue(coord.has_interruptible_turn(10))

        self.memory.add(m3)
        coord.submit_message(m3, mentioned=False)
        await asyncio.wait_for(done.wait(), timeout=1.0)

        # Owner remains Alice (id=1), anchor advances to Bob's clarification (id=3).
        self.assertEqual([("alice", 1, 3)], completed)

    async def test_multiline_correction_burst_collapses_into_one_restart(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono what do you think about Citrus?", author_id=1))
        m2 = msg(2, "alice", "wait", author_id=1)
        m3 = msg(3, "alice", "not the fruit", author_id=1)
        m4 = msg(4, "alice", "the anime", author_id=1)

        first_started = asyncio.Event()
        done = asyncio.Event()
        attempts = []

        async def respond(ctx):
            attempts.append(ctx.anchor_message.id)
            if ctx.anchor_message.id == 1:
                first_started.set()
                await asyncio.sleep(5)
            ctx.mark_committed()
            done.set()

        coord = self.make_coordinator(
            respond,
            decide_fn=AsyncMock(return_value=decision(True, 0.95)),
        )

        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        for follow_up in (m2, m3, m4):
            self.memory.add(follow_up)
            coord.submit_message(follow_up, mentioned=False)
            await asyncio.sleep(0.02)

        await asyncio.wait_for(done.wait(), timeout=1.0)
        # Only initial attempt (1) and one settled restart (4), never intermediate 2 or 3.
        self.assertEqual([1, 4], attempts)

    async def test_committed_turn_is_never_cancelled_and_queues_new_mention(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono remind me in 5m", author_id=1))
        m2 = msg(2, "alice", "@nabemono actually make it 10m", author_id=1)

        committed = asyncio.Event()
        release_first = asyncio.Event()
        both_done = asyncio.Event()
        completed = []

        async def respond(ctx):
            if ctx.owner_message.id == 1:
                ctx.mark_committed()
                committed.set()
                await release_first.wait()
            completed.append((ctx.owner_message.id, ctx.anchor_message.id))
            if len(completed) == 2:
                both_done.set()

        decide = AsyncMock(return_value=decision(True, 0.99))
        coord = self.make_coordinator(respond, decide_fn=decide)

        coord.submit_message(m1, mentioned=True)
        await committed.wait()
        self.assertFalse(coord.has_interruptible_turn(10))

        self.memory.add(m2)
        coord.submit_message(m2, mentioned=True)
        release_first.set()
        await asyncio.wait_for(both_done.wait(), timeout=1.0)

        # Decision API was skipped because turn 1 had already committed.
        decide.assert_not_awaited()
        self.assertEqual([(1, 1), (2, 2)], completed)

    async def test_commit_during_inflight_decision_queues_mention_without_cancelling(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono search this", author_id=1))
        m2 = msg(2, "alice", "@nabemono wait clarify", author_id=1)

        first_started = asyncio.Event()
        decide_started = asyncio.Event()
        finish_decide = asyncio.Event()
        both_done = asyncio.Event()
        completed = []

        async def slow_decide(messages, active, new_message):
            decide_started.set()
            await finish_decide.wait()
            return decision(True, 0.99)

        async def respond(ctx):
            if ctx.owner_message.id == 1:
                first_started.set()
                await decide_started.wait()
                ctx.mark_committed()
                finish_decide.set()
            completed.append((ctx.owner_message.id, ctx.anchor_message.id))
            if len(completed) == 2:
                both_done.set()

        coord = self.make_coordinator(respond, decide_fn=slow_decide)
        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        self.memory.add(m2)
        coord.submit_message(m2, mentioned=True)

        await asyncio.wait_for(both_done.wait(), timeout=1.0)
        self.assertEqual([(1, 1), (2, 2)], completed)

    async def test_max_interruptions_caps_restarts(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono q", author_id=1))
        m2 = msg(2, "alice", "clarify 1", author_id=1)
        m3 = msg(3, "alice", "@nabemono clarify 2", author_id=1)

        started = []
        release_second = asyncio.Event()
        all_done = asyncio.Event()
        completed = []

        async def respond(ctx):
            started.append(ctx.anchor_message.id)
            if ctx.anchor_message.id == 1:
                await asyncio.sleep(5)
            elif ctx.anchor_message.id == 2:
                await release_second.wait()
            ctx.mark_committed()
            completed.append((ctx.owner_message.id, ctx.anchor_message.id))
            if len(completed) == 2:
                all_done.set()

        with patch.object(turns, "TURN_MAX_INTERRUPTIONS", 1):
            coord = self.make_coordinator(
                respond,
                decide_fn=AsyncMock(return_value=decision(True, 0.99)),
            )
            coord.submit_message(m1, mentioned=True)
            await asyncio.sleep(0.01)
            self.memory.add(m2)
            coord.submit_message(m2, mentioned=False)
            # Wait for settle + restarted attempt 2 to begin.
            for _ in range(50):
                if 2 in started:
                    break
                await asyncio.sleep(0.01)
            self.assertIn(2, started)
            # Cap reached: m3 cannot interrupt attempt 2, so it queues as its own turn.
            self.memory.add(m3)
            coord.submit_message(m3, mentioned=True)
            release_second.set()
            await asyncio.wait_for(all_done.wait(), timeout=1.0)

        self.assertEqual([(1, 2), (3, 3)], completed)

    async def test_interleaved_queued_mention_is_excluded_from_restarted_turn(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono how do i cook rice", author_id=1))
        m2 = msg(2, "bob", "@nabemono who is the president", author_id=2)
        m3 = msg(3, "alice", "jasmine rice specifically", author_id=1)

        first_started = asyncio.Event()
        both_done = asyncio.Event()
        seen = []

        async def decide(messages, active, new_message):
            if new_message.id == 2:
                return decision(False, 0.05)
            return decision(True, 0.95)

        async def respond(ctx):
            if ctx.owner_message.id == 1 and ctx.anchor_message.id == 1:
                first_started.set()
                await asyncio.sleep(5)
            ctx.mark_committed()
            seen.append((ctx.owner_message.id, ctx.anchor_message.id, set(ctx.exclude_message_ids)))
            if len(seen) == 2:
                both_done.set()

        coord = self.make_coordinator(respond, decide_fn=decide)
        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        self.memory.add(m2)
        coord.submit_message(m2, mentioned=True)
        await asyncio.sleep(0.02)  # m2 queued
        self.memory.add(m3)
        coord.submit_message(m3, mentioned=False)  # interrupts m1 while m2 is queued

        await asyncio.wait_for(both_done.wait(), timeout=1.0)
        # Restarted m1 (anchor=3) excludes queued m2; then m2 runs with no exclusions.
        self.assertEqual([(1, 3, {2}), (2, 2, set())], seen)

    async def test_decision_error_fails_safe_and_still_queues_mentions(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono first", author_id=1))
        m2 = msg(2, "alice", "@nabemono second", author_id=1)

        first_started = asyncio.Event()
        release_first = asyncio.Event()
        both_done = asyncio.Event()
        completed = []

        async def respond(ctx):
            if ctx.owner_message.id == 1:
                first_started.set()
                await release_first.wait()
            completed.append(ctx.owner_message.id)
            if len(completed) == 2:
                both_done.set()

        coord = self.make_coordinator(
            respond,
            decide_fn=AsyncMock(side_effect=RuntimeError("gemini down")),
        )
        coord.submit_message(m1, mentioned=True)
        await first_started.wait()
        self.memory.add(m2)
        coord.submit_message(m2, mentioned=True)
        await asyncio.sleep(0.02)
        release_first.set()

        await asyncio.wait_for(both_done.wait(), timeout=1.0)
        self.assertEqual([1, 2], completed)

    async def test_autonomous_join_serializes_with_mentions_and_is_not_interruptible(self):
        m1 = self.memory.add(msg(1, "alice", "anyone want ramen", author_id=1))
        m2 = msg(2, "bob", "@nabemono hi", author_id=2)

        join_started = asyncio.Event()
        release_join = asyncio.Event()
        both_done = asyncio.Event()
        order = []

        async def respond(ctx):
            if ctx.autonomous == "join":
                join_started.set()
                await release_join.wait()
            order.append((ctx.owner_message.id, ctx.autonomous))
            if len(order) == 2:
                both_done.set()

        decide = AsyncMock(return_value=decision(True, 0.99))
        coord = self.make_coordinator(respond, decide_fn=decide)

        auto_task = asyncio.create_task(coord.submit_autonomous(m1, "join"))
        await join_started.wait()
        self.assertFalse(coord.has_interruptible_turn(10))

        self.memory.add(m2)
        coord.submit_message(m2, mentioned=True)
        release_join.set()
        await auto_task
        await asyncio.wait_for(both_done.wait(), timeout=1.0)

        decide.assert_not_awaited()
        self.assertEqual([(1, "join"), (2, False)], order)

    async def test_autonomous_reply_can_be_interrupted_and_awaits_restarted_turn(self):
        m1 = self.memory.add(msg(1, "alice", "nabemono what about Citrus?", author_id=1))
        m2 = msg(2, "alice", "@nabemono the anime", author_id=1)

        first_started = asyncio.Event()
        mention_events = []
        completed = []

        async def respond(ctx):
            if ctx.anchor_message.id == 1:
                first_started.set()
                await asyncio.sleep(5)
            ctx.mark_committed()
            completed.append((ctx.owner_message.id, ctx.anchor_message.id, ctx.autonomous))

        coord = self.make_coordinator(
            respond,
            decide_fn=AsyncMock(return_value=decision(True, 0.95)),
            on_started=lambda cid: mention_events.append(("start", cid)),
            on_finished=lambda cid: mention_events.append(("finish", cid)),
        )

        auto_task = asyncio.create_task(coord.submit_autonomous(m1, "reply"))
        await first_started.wait()
        self.memory.add(m2)
        coord.submit_message(m2, mentioned=True)

        await asyncio.wait_for(auto_task, timeout=1.0)
        self.assertEqual([(1, 2, "reply")], completed)
        # Absorbing a mention into an autonomous reply holds the mention lock until completion.
        self.assertEqual([("start", 10), ("finish", 10)], mention_events)

    async def test_settle_waits_for_inflight_decision_near_deadline(self):
        m1 = self.memory.add(msg(1, "alice", "@nabemono Citrus?", author_id=1))
        m2 = msg(2, "alice", "wait", author_id=1)
        m3 = msg(3, "alice", "the anime", author_id=1)

        first_started = asyncio.Event()
        done = asyncio.Event()
        attempts = []

        async def decide(messages, active, new_message):
            if new_message.id == 3:
                # Takes longer than the remaining settle time after m2.
                await asyncio.sleep(0.06)
            return decision(True, 0.95)

        async def respond(ctx):
            attempts.append(ctx.anchor_message.id)
            if ctx.anchor_message.id == 1:
                first_started.set()
                await asyncio.sleep(5)
            ctx.mark_committed()
            done.set()

        coord = self.make_coordinator(respond, decide_fn=decide)
        coord.submit_message(m1, mentioned=True)
        await first_started.wait()

        self.memory.add(m2)
        coord.submit_message(m2, mentioned=False)
        await asyncio.sleep(0.02)
        self.memory.add(m3)
        coord.submit_message(m3, mentioned=False)

        await asyncio.wait_for(done.wait(), timeout=1.0)
        self.assertEqual([1, 3], attempts)


if __name__ == "__main__":
    unittest.main()
