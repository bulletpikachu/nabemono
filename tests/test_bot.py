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
            patch.object(bot.message_index, "upsert_message") as upsert_mock,
            patch.object(bot.response_memory, "add_message", new=AsyncMock()) as add_mock,
            patch.object(bot.autonomy, "observe"),
        ):
            await bot.on_message(cmd_autonomy_on_bot)
            await bot.on_message(cmd_info_on_other)

        channel.send.assert_not_awaited()
        add_mock.assert_not_awaited()
        upsert_mock.assert_not_called()

    async def test_info_requests_and_results_are_excluded_from_context(self):
        bot_user = SimpleNamespace(id=999, name="nabemono")
        other_user = SimpleNamespace(id=111, name="alice", bot=False)
        bot_msg = SimpleNamespace(id=800, author=bot_user, content="hello")
        sent_info_msg = SimpleNamespace(
            id=802,
            author=bot_user,
            channel=None,
            content="```Message #800...```",
            mentions=[],
            reference=None,
        )
        channel = SimpleNamespace(
            id=10,
            send=AsyncMock(return_value=sent_info_msg),
            typing=MagicMock(return_value=_FakeTyping()),
        )
        sent_info_msg.channel = channel
        cmd_msg = SimpleNamespace(
            id=801,
            author=other_user,
            channel=channel,
            guild=SimpleNamespace(),
            content="info",
            mentions=[],
            reference=SimpleNamespace(message_id=800, resolved=bot_msg),
        )
        record = ResponseAnalytics(
            message_id=800,
            request_message_id=799,
            channel_id=10,
            model="gemini",
            timestamp=datetime(2026, 7, 21, 12, 0, 0, tzinfo=timezone.utc),
            latency_ms=100,
            input_tokens=5000,
            cached_tokens=4500,
            output_tokens=20,
            thought_tokens=5,
            tool_tokens=0,
            total_tokens=5025,
            tool_steps=0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ResponseAnalyticsStore(Path(tmpdir) / "response.jsonl")
            store.append(record)
            bot._info_response_message_ids.clear()
            with (
                patch.object(bot.client._connection, "user", bot_user),
                patch.object(bot, "analytics_store", store),
                patch.object(bot.message_index, "upsert_message") as upsert_mock,
                patch.object(bot.response_memory, "add_message", new=AsyncMock()) as add_mock,
            ):
                await bot.on_message(cmd_msg)
                # Simulate Discord echoing the bot's own info reply back to on_message.
                await bot.on_message(sent_info_msg)

        channel.send.assert_awaited_once()
        self.assertIn("4500 cached, 90%", channel.send.await_args.args[0])
        add_mock.assert_not_awaited()
        upsert_mock.assert_not_called()


class SyncCommandsTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_commands_uses_normal_tree_sync_when_no_error(self):
        fake_synced = [SimpleNamespace(name="iou")]
        fake_client = SimpleNamespace(
            tree=SimpleNamespace(sync=AsyncMock(return_value=fake_synced)),
        )
        result = await bot._sync_commands(fake_client)
        self.assertEqual(fake_synced, result)
        fake_client.tree.sync.assert_awaited_once()

    async def test_sync_commands_preserves_entry_point_command_on_50240(self):
        response = SimpleNamespace(status=400, reason="Bad Request")
        err_50240 = bot.discord.HTTPException(
            response,
            {"code": 50240, "message": "You cannot remove this app's Entry Point command"},
        )
        entry_point = {"id": "999", "application_id": "123", "name": "launch", "type": 4}
        old_slash = {"id": "888", "application_id": "123", "name": "old", "type": 1}
        local_cmd = SimpleNamespace(to_dict=MagicMock(return_value={"name": "iou", "type": 1}))
        bulk_upsert_result = [
            {"id": "1", "application_id": "123", "name": "iou", "description": "iou", "type": 1},
            {"id": "999", "application_id": "123", "name": "launch", "description": "", "type": 4},
        ]
        fake_client = SimpleNamespace(
            application_id=123,
            tree=SimpleNamespace(
                sync=AsyncMock(side_effect=err_50240),
                _get_all_commands=MagicMock(return_value=[local_cmd]),
                translator=None,
                _state=SimpleNamespace(),
            ),
            http=SimpleNamespace(
                get_global_commands=AsyncMock(return_value=[old_slash, entry_point]),
                bulk_upsert_global_commands=AsyncMock(return_value=bulk_upsert_result),
            ),
        )

        synced = await bot._sync_commands(fake_client)

        self.assertEqual(2, len(synced))
        fake_client.http.get_global_commands.assert_awaited_once_with(123)
        fake_client.http.bulk_upsert_global_commands.assert_awaited_once_with(
            123,
            payload=[{"name": "iou", "type": 1}, entry_point],
        )

    async def test_sync_commands_reraises_other_http_errors(self):
        response = SimpleNamespace(status=500, reason="Internal Server Error")
        err_500 = bot.discord.HTTPException(response, {"code": 0, "message": "boom"})
        fake_client = SimpleNamespace(
            application_id=123,
            tree=SimpleNamespace(sync=AsyncMock(side_effect=err_500)),
            http=SimpleNamespace(get_global_commands=AsyncMock()),
        )

        with self.assertRaises(bot.discord.HTTPException):
            await bot._sync_commands(fake_client)
        fake_client.http.get_global_commands.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
