import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from types import SimpleNamespace

from src.prompts import build_prompt, message_to_turn
from src.short_term_memory import StoredImage, StoredMessage


class PromptTests(unittest.TestCase):
    def make_message(self, images=None, steps_dump=None):
        author = SimpleNamespace(id=1, name="bushima")
        channel = SimpleNamespace(id=10)
        mention = SimpleNamespace(id=2, name="friend")
        return StoredMessage(
            id=100,
            attachments=[],
            author=author,
            channel=channel,
            content="caption this <@2>",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            mentions=[mention],
            images=images,
            steps_dump=steps_dump,
        )

    def make_image(self, image_id="img7", description="a cat on a sofa"):
        image = StoredImage(
            attachment_id=200,
            filename="image.jpg",
            content_type="image/jpeg",
            size=10,
            cache_path="/tmp/unused-nabemono-image.jpg",
        )
        image.image_id = image_id
        image.description = description
        return image

    def test_message_to_turn_replaces_images_with_descriptions(self):
        turns = message_to_turn(self.make_message(images=[self.make_image()]))

        self.assertEqual(1, len(turns))
        self.assertEqual("user_input", turns[0]["type"])
        self.assertEqual(
            [{
                "type": "text",
                "text": "bushima: caption this @friend\n[img7: a cat on a sofa]",
            }],
            turns[0]["content"],
        )

    def test_message_to_turn_never_sends_image_data(self):
        turns = message_to_turn(self.make_message(images=[self.make_image()]))

        self.assertTrue(all(block["type"] == "text" for block in turns[0]["content"]))

    def test_message_to_turn_marks_missing_description(self):
        image = self.make_image(description=None)

        turns = message_to_turn(self.make_message(images=[image]))

        self.assertIn("[img7: description unavailable]", turns[0]["content"][0]["text"])

    def test_message_to_turn_prefers_steps_dump(self):
        steps_dump = [{"type": "assistant_message", "content": "cached"}]

        self.assertIs(
            steps_dump,
            message_to_turn(self.make_message(steps_dump=steps_dump)),
        )

    def test_image_message_keeps_saved_reply_and_tool_steps(self):
        saved = [
            {"type": "user_input", "content": [{"type": "text", "text": "old user turn"}]},
            {"type": "function_call", "id": "c1", "name": "web_search", "arguments": {"query": "x"}},
            {"type": "function_result", "name": "web_search", "call_id": "c1",
             "result": [{"type": "text", "text": "found"}]},
            {"type": "assistant_message", "content": [{"type": "text", "text": "that's a cat"}]},
        ]
        message = self.make_message(images=[self.make_image()], steps_dump=saved)

        turns = message_to_turn(message)

        self.assertEqual(["user_input", "function_call", "function_result", "assistant_message"],
                         [turn["type"] for turn in turns])
        # The user turn is rebuilt with the current image text, not the saved one.
        self.assertIn("[img7: a cat on a sofa]", turns[0]["content"][0]["text"])
        self.assertEqual(saved[1:], turns[1:])

    def test_message_to_turn_keeps_image_message_when_steps_dump_exists(self):
        message = self.make_message(
            images=[self.make_image()],
            steps_dump=[{"type": "assistant_message", "content": "cached"}],
        )

        turns = message_to_turn(message)

        self.assertEqual("user_input", turns[0]["type"])
        self.assertIn("[img7: a cat on a sofa]", turns[0]["content"][0]["text"])


class ReplyContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_prompt_prepends_replied_message_to_current_turn(self):
        author = SimpleNamespace(id=1, name="bushima")
        channel = SimpleNamespace(id=10)
        message = StoredMessage(
            id=100,
            attachments=[],
            author=author,
            channel=channel,
            content="<@9> what do you mean?",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            mentions=[SimpleNamespace(id=9, name="nabemono")],
        )
        message.reference = SimpleNamespace(
            message_id=99,
            resolved=SimpleNamespace(content="the original message"),
        )
        memory = SimpleNamespace(get_messages=lambda *args: [message])

        with (
            patch("src.prompts.load_system_prompt", return_value="{affection} {time}"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch("builtins.print"),
        ):
            _, turns = await build_prompt(message, memory=memory)

        self.assertEqual(
            (
                '[REPLIED TO MESSAGE: "the original message"]\n'
                "bushima: @nabemono what do you mean?"
            ),
            turns[0]["content"][0]["text"],
        )


if __name__ == "__main__":
    unittest.main()
