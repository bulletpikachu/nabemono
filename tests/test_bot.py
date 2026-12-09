import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src import bot
from src.analytics import (
    AutonomyAnalyticsStore,
    AutonomyDecisionRecord,
    ResponseAnalytics,
    ResponseAnalyticsStore,
)


def _msg(message_id, channel_id=10):
    return SimpleNamespace(id=message_id, channel=SimpleNamespace(id=channel_id))


class FakeMemory:
    def __init__(self, messages):
        self._messages = list(messages)

    def get_messages(self, channel_id):
        return [m for m in self._messages if m.channel.id == channel_id]


class HasNewerMessagesTests(unittest.TestCase):
    def test_false_when_memory_is_empty(self):
        with patch.object(bot, "response_memory", FakeMemory([])):
            self.assertFalse(bot._has_newer_messages(_msg(100)))

    def test_false_when_anchor_is_newest(self):
        messages = [_msg(90), _msg(100)]
        with patch.object(bot, "response_memory", FakeMemory(messages)):
            self.assertFalse(bot._has_newer_messages(_msg(100)))

    def test_false_when_older_message_appended_after_anchor(self):
        messages = [_msg(100), _msg(95)]
        with patch.object(bot, "response_memory", FakeMemory(messages)):
            self.assertFalse(bot._has_newer_messages(_msg(100)))

    def test_true_when_newer_message_exists(self):
        messages = [_msg(100), _msg(105)]
        with patch.object(bot, "response_memory", FakeMemory(messages)):
            self.assertTrue(bot._has_newer_messages(_msg(100)))

    def test_true_when_newer_message_followed_by_delayed_older_message(self):
        messages = [_msg(100), _msg(105), _msg(95)]
        with patch.object(bot, "response_memory", FakeMemory(messages)):
            self.assertTrue(bot._has_newer_messages(_msg(100)))


class InfoFormattingAndAnalyticsTests(unittest.TestCase):
    def _record(self, api_key=""):
        return ResponseAnalytics(
            message_id=200,
            request_message_id=199,
            channel_id=10,
            model="gemini-3.5-flash-lite",
            timestamp=datetime(2026, 7, 21, 12, 0, 0, tzinfo=timezone.utc),
            latency_ms=123,
            input_tokens=10,
            output_tokens=20,
            thought_tokens=5,
            tool_tokens=2,
            total_tokens=37,
            tool_steps=1,
            api_key=api_key,
        )

    def test_format_info_message_includes_api_key_or_unknown(self):
        self.assertIn("Key: GOOGLE_API_KEY\n", bot._format_info_message(self._record("GOOGLE_API_KEY")))
        self.assertIn(
            "Key: GEMINI_RESPONSE_API_KEY\n",
            bot._format_info_message(self._record("GEMINI_RESPONSE_API_KEY")),
        )
        self.assertIn("Key: unknown\n", bot._format_info_message(self._record("")))

    def test_store_response_analytics_persists_api_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ResponseAnalyticsStore(Path(tmpdir) / "analytics.jsonl")
            request_msg = SimpleNamespace(
                id=199,
                channel=SimpleNamespace(id=10),
                created_at=datetime(2026, 7, 21, 12, 0, 0, tzinfo=timezone.utc),
            )
            analytics_info = {
                "model": "gemini-3.5-flash-lite",
                "api_key": "GEMINI_RESPONSE_API_KEY",
                "input_tokens": 10,
                "output_tokens": 20,
                "thought_tokens": 5,
                "tool_tokens": 2,
                "total_tokens": 37,
                "tool_steps": 1,
                "thought_signatures": [],
                "tool_results": [],
            }
            with patch.object(bot, "analytics_store", store):
                bot._store_response_analytics(
                    200,
                    datetime(2026, 7, 21, 12, 0, 1, tzinfo=timezone.utc),
                    request_msg,
                    analytics_info,
                )

            loaded = store.find_by_message_id(200)
            self.assertIsNotNone(loaded)
            self.assertEqual("GEMINI_RESPONSE_API_KEY", loaded.api_key)


class _FakeTyping:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class AutonomyInfoCommandTests(unittest.IsolatedAsyncioTestCase):
    def _autonomy_record(self, **overrides):
        defaults = dict(
            message_id=500,
            channel_id=10,
            kind="join",
            model="gemini-decision-1",
            timestamp=datetime(2026, 7, 21, 12, 0, 0, tzinfo=timezone.utc),
            respond=False,
            confidence=0.42,
            threshold=0.5,
            acted=False,
            outcome="stay quiet",
            target_message_id=None,
            target_probability=None,
            message_target_probability=None,
            reason="p(yes)=0.42",
        )
        defaults.update(overrides)
        return AutonomyDecisionRecord(**defaults)

    def test_format_autonomy_info_message_formats_multiple_checks_and_targets(self):
        records = [
            self._autonomy_record(
                message_id=500,
                kind="reply",
                confidence=0.25,
                threshold=0.7,
                outcome="stay quiet",
                target_message_id=499,
                target_probability=0.80,
                message_target_probability=0.20,
            ),
            self._autonomy_record(
                message_id=500,
                kind="join",
                respond=True,
                confidence=0.88,
                threshold=0.5,
                acted=True,
                outcome="reply",
                target_message_id=500,
                target_probability=0.91,
                message_target_probability=0.91,
            ),
            self._autonomy_record(
                message_id=505,
                kind="join",
                respond=True,
                confidence=0.77,
                threshold=0.5,
                acted=True,
                outcome="reply",
                target_message_id=500,
                target_probability=0.60,
            ),
        ]

        formatted = bot._format_autonomy_info_message(500, records)
        self.assertIn("Message #500 autonomy", formatted)
        self.assertIn("Model: gemini-decision-1", formatted)
        self.assertIn("reply check: p(yes)=0.25 (threshold 0.70) -> stay quiet", formatted)
        self.assertIn("Target: #499 (p=0.80, this msg p=0.20)", formatted)
        self.assertIn("join check: p(yes)=0.88 (threshold 0.50) -> reply", formatted)
        self.assertIn("Target: #500 (p=0.91)", formatted)
        self.assertIn("Triggered by: #505", formatted)

    def test_format_autonomy_info_message_handles_single_message_without_target_choice(self):
        record = self._autonomy_record(
            message_id=500,
            kind="join",
            confidence=0.12,
            threshold=0.5,
            outcome="stay quiet",
            message_target_probability=0.55,
        )
        formatted = bot._format_autonomy_info_message(500, [record])
        self.assertIn("join check: p(yes)=0.12 (threshold 0.50) -> stay quiet", formatted)
        self.assertIn("Target p: 0.55", formatted)
        self.assertNotIn("Target: #", formatted)

    async def test_info_autonomy_replies_with_scores_for_other_users_message(self):
        bot_user = SimpleNamespace(id=999, name="nabemono")
        other_user = SimpleNamespace(id=111, name="alice", bot=False)
        target_msg = SimpleNamespace(id=500, author=other_user, content="anyone know?")
        channel = SimpleNamespace(
            id=10,
            send=AsyncMock(),
            typing=MagicMock(return_value=_FakeTyping()),
        )
        cmd_msg = SimpleNamespace(
            id=501,
            author=other_user,
            channel=channel,
            guild=SimpleNamespace(),
            content="  INFO  -AUTONOMY ",
            mentions=[],
            reference=SimpleNamespace(message_id=500, resolved=target_msg),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            store = AutonomyAnalyticsStore(Path(tmpdir) / "autonomy.jsonl")
            store.append(
                self._autonomy_record(
                    message_id=500,
                    kind="join",
                    confidence=0.42,
                    threshold=0.5,
                    outcome="stay quiet",
                )
            )
            with (
                patch.object(bot.client._connection, "user", bot_user),
                patch.object(bot, "autonomy_analytics_store", store),
                patch.object(bot.message_index, "upsert_message"),
                patch.object(bot.response_memory, "add_message", new=AsyncMock()),
                patch.object(bot.autonomy, "observe") as observe_mock,
                patch.object(bot.turn_coordinator, "submit_message") as submit_mock,
            ):
                await bot.on_message(cmd_msg)

        channel.send.assert_awaited_once()
        sent_text = channel.send.await_args.args[0]
        self.assertIn("Message #500 autonomy", sent_text)
        self.assertIn("p(yes)=0.42", sent_text)
        observe_mock.assert_not_called()
        submit_mock.assert_not_called()

    async def test_info_autonomy_returns_no_records_when_absent(self):
        bot_user = SimpleNamespace(id=999, name="nabemono")
        other_user = SimpleNamespace(id=111, name="alice", bot=False)
        target_msg = SimpleNamespace(id=600, author=other_user, content="hi")
        channel = SimpleNamespace(
            id=10,
            send=AsyncMock(),
            typing=MagicMock(return_value=_FakeTyping()),
        )
        cmd_msg = SimpleNamespace(
            id=601,
            author=other_user,
            channel=channel,
            guild=SimpleNamespace(),
            content="info -autonomy",
            mentions=[],
            reference=SimpleNamespace(message_id=600, resolved=target_msg),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            store = AutonomyAnalyticsStore(Path(tmpdir) / "autonomy.jsonl")
            with (
                patch.object(bot.client._connection, "user", bot_user),
                patch.object(bot, "autonomy_analytics_store", store),
                patch.object(bot.message_index, "upsert_message"),
                patch.object(bot.response_memory, "add_message", new=AsyncMock()),
                patch.object(bot.autonomy, "observe") as observe_mock,
            ):
                await bot.on_message(cmd_msg)

        channel.send.assert_awaited_once_with("No records")
        observe_mock.assert_not_called()

    async def test_info_autonomy_ignores_bots_own_message_and_info_ignores_others(self):
        bot_user = SimpleNamespace(id=999, name="nabemono")
        other_user = SimpleNamespace(id=111, name="alice", bot=False)
        bot_msg = SimpleNamespace(id=700, author=bot_user, content="hello")
        other_msg = SimpleNamespace(id=701, author=other_user, content="hi")
        channel = SimpleNamespace(
            id=10,
            send=AsyncMock(),
            typing=MagicMock(return_value=_FakeTyping()),
        )

        cmd_autonomy_on_bot = SimpleNamespace(
            id=702,
            author=other_user,
            channel=channel,
            guild=SimpleNamespace(),
            content="info -autonomy",
            mentions=[],
            reference=SimpleNamespace(message_id=700, resolved=bot_msg),
        )
        cmd_info_on_other = SimpleNamespace(
            id=703,
            author=other_user,
            channel=channel,
            guild=SimpleNamespace(),
            content="info",
            mentions=[],
            reference=SimpleNamespace(message_id=701, resolved=other_msg),
        )

        with (
            patch.object(bot.client._connection, "user", bot_user),
            patch.object(bot.message_index, "upsert_message"),
            patch.object(bot.response_memory, "add_message", new=AsyncMock()),
            patch.object(bot.autonomy, "observe"),
        ):
            await bot.on_message(cmd_autonomy_on_bot)
            await bot.on_message(cmd_info_on_other)

        channel.send.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
