import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from src.short_term_memory import MemoryManager, StoredMessage


class ShortTermMemoryTests(unittest.TestCase):
    def make_discord_message(self):
        author = SimpleNamespace(id=1, name="bushima")
        channel = SimpleNamespace(id=10)
        mention = SimpleNamespace(id=2, name="friend")
        return SimpleNamespace(
            id=100,
            attachments=("attachment",),
            author=author,
            channel=channel,
            content="hello <@2> — hi",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            mentions=(mention,),
        )

    def test_add_message_converts_discord_message_to_stored_message(self):
        memory = MemoryManager(max_messages=10)
        discord_message = self.make_discord_message()

        memory.add_message(discord_message)

        messages = memory.get_messages(discord_message.channel.id)
        self.assertEqual(1, len(messages))
        self.assertIsInstance(messages[0], StoredMessage)
        self.assertEqual(discord_message.id, messages[0].id)
        self.assertEqual("hello <@2>  hi", messages[0].content)
        self.assertEqual(list(discord_message.attachments), messages[0].attachments)
        self.assertEqual(list(discord_message.mentions), messages[0].mentions)
        self.assertEqual([], messages[0].steps_dump)

    def test_add_message_accepts_existing_stored_message(self):
        memory = MemoryManager(max_messages=10)
        stored_message = StoredMessage.from_discord(self.make_discord_message())

        memory.add_message(stored_message)

        self.assertIs(stored_message, memory.get_messages(stored_message.channel.id)[0])


if __name__ == "__main__":
    unittest.main()
