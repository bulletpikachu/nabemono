import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import autonomy
from src.autonomy import AutonomyManager


def msg(id, name, content, channel_id=10):
    return SimpleNamespace(id=id, author=SimpleNamespace(name=name), channel=SimpleNamespace(id=channel_id),
                           content=content, images=[], steps_dump=[])


class LoggingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patches = [
            patch.object(autonomy, "AUTONOMY_QUIET_SECONDS", 0.02),
            patch.object(autonomy, "AUTONOMY_MIN_CONFIDENCE", 0.7),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(autonomy.set_verbose, autonomy.verbose())
        self.messages = [msg(1, "alice", "anyone know a good ramen place?")]
        self.memory = SimpleNamespace(get_messages=lambda channel_id: self.messages)

    async def asyncTearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def manager(self, decision):
        return AutonomyManager(self.memory, AsyncMock(), channel_ids={10}, decide_fn=AsyncMock(return_value=decision))

    def logged(self, printer):
        return [call.args[0] for call in printer.call_args_list]

    async def test_detailed_mode_logs_each_message_and_decision_confidence(self):
        autonomy.set_verbose(True)
        manager = self.manager({"respond": False, "confidence": 0.42, "reason": "small talk", "target_message_id": ""})

        with patch("builtins.print") as printer:
            manager.observe(self.messages[0])
            await asyncio.sleep(0.1)

        lines = self.logged(printer)
        self.assertTrue(any("message 1 from alice" in line and "join check in 0s" in line
                            and "reply check" not in line for line in lines), lines)
        decision = next(line for line in lines if "join check: confidence 0.42" in line)
        self.assertIn("join check:", decision)
        self.assertIn("threshold 0.70", decision)
        self.assertIn("stay quiet", decision)
        self.assertIn("small talk", decision)

    async def test_follow_up_messages_log_an_immediate_reply_check(self):
        autonomy.set_verbose(True)
        manager = self.manager({"respond": False, "confidence": 0.1, "reason": "", "target_message_id": ""})
        manager.note_bot_spoke(10)

        with patch("builtins.print") as printer:
            manager.observe(self.messages[0])
            await asyncio.sleep(0.05)

        self.assertTrue(any("reply check now (follow-up 1/" in line for line in self.logged(printer)))

    async def test_default_mode_logs_only_replies(self):
        autonomy.set_verbose(False)
        quiet = self.manager({"respond": False, "confidence": 0.42, "reason": "small talk", "target_message_id": ""})
        reply = self.manager({"respond": True, "confidence": 0.9, "reason": "asked the room", "target_message_id": "1"})

        with patch("builtins.print") as printer:
            quiet.observe(self.messages[0])
            await asyncio.sleep(0.1)
            await reply.check(10)

        lines = self.logged(printer)
        self.assertEqual(1, len(lines), lines)
        self.assertIn("join check: replying to message 1 from alice (confidence 0.90): asked the room", lines[0])

    async def test_mention_skip_is_logged_only_in_detailed_mode(self):
        for enabled, expected in ((False, 0), (True, 1)):
            autonomy.set_verbose(enabled)
            manager = self.manager(None)
            with patch("builtins.print") as printer:
                manager.observe(self.messages[0])
                manager.mention_reply_started(10)
                manager.mention_reply_finished(10)
            self.assertEqual(expected, sum("answering a mention" in line for line in self.logged(printer)))


class StartupSummaryTests(unittest.TestCase):
    def test_warns_when_no_channels_are_set(self):
        manager = AutonomyManager(SimpleNamespace(), AsyncMock(), channel_ids=set())

        self.assertIn("set CHANNEL_ID", manager.startup_summary())

    def test_lists_channels_and_logging_mode(self):
        self.addCleanup(autonomy.set_verbose, autonomy.verbose())
        autonomy.set_verbose(True)
        manager = AutonomyManager(SimpleNamespace(), AsyncMock(), channel_ids={42})

        summary = manager.startup_summary()

        self.assertIn("channels: 42", summary)
        self.assertIn("detailed logging on", summary)


class ChannelTests(unittest.TestCase):
    def test_defaults_to_channel_ids(self):
        with patch.object(autonomy, "CHANNEL_IDS", frozenset({1509365973633732789, 42})):
            manager = AutonomyManager(SimpleNamespace(), AsyncMock())

        self.assertEqual({1509365973633732789, 42}, manager.channel_ids)
        self.assertTrue(manager.enabled_for(42))
        self.assertFalse(manager.enabled_for(7))

    def test_unset_channel_id_enables_nothing(self):
        with patch.object(autonomy, "CHANNEL_IDS", frozenset()):
            manager = AutonomyManager(SimpleNamespace(), AsyncMock())

        self.assertEqual(set(), manager.channel_ids)

    def test_parse_channel_ids(self):
        from src.config import parse_channel_ids

        with patch("builtins.print"):
            self.assertEqual({1, 2, 3}, parse_channel_ids(" 1, 2,,3 ,"))
            self.assertEqual({5}, parse_channel_ids("5"))
            self.assertEqual(frozenset(), parse_channel_ids(""))
            self.assertEqual(frozenset(), parse_channel_ids(None))
            self.assertEqual({7}, parse_channel_ids("abc, 7, 0"))


class MainFlagTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(autonomy.set_verbose, autonomy.verbose())

    def test_log_autonomy_flag_turns_on_detailed_mode(self):
        from src import main as entry

        for flag in ("--verbose", "-v", "--log-autonomy"):
            with self.subTest(flag=flag):
                autonomy.set_verbose(False)
                with patch("src.bot.run_bot") as run_bot:
                    entry.main([flag])

                self.assertTrue(autonomy.verbose())
                run_bot.assert_called_once()

    def test_without_flag_mode_is_unchanged(self):
        from src import main as entry

        autonomy.set_verbose(False)
        with patch("src.bot.run_bot"):
            entry.main([])

        self.assertFalse(autonomy.verbose())


if __name__ == "__main__":
    unittest.main()
