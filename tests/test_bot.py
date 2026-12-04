import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src import bot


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


if __name__ == "__main__":
    unittest.main()
