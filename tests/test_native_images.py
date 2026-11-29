import base64
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import prompts, vision
from src.prompts import build_prompt, message_to_turn
from src.response import _history_to_messages, _tool_definitions
from src.short_term_memory import StoredImage, StoredMessage


class NativeImageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        vision._registry.clear()
        self.native = patch.object(vision, "RESPONSE_IMAGE_MODE", "native")
        self.native.start()

    async def asyncTearDown(self):
        self.native.stop()
        vision._registry.clear()
        self.temp_dir.cleanup()

    def image(self, image_id, data=b"png-bytes"):
        path = Path(self.temp_dir.name) / f"{image_id}.png"
        path.write_bytes(data)
        image = StoredImage(attachment_id=1, filename=path.name, content_type="image/png",
                            size=len(data), cache_path=path)
        image.image_id = image_id
        return image

    def message(self, id, images, content="look"):
        return StoredMessage(
            id=id, attachments=[], author=SimpleNamespace(id=1, name="bushima"),
            channel=SimpleNamespace(id=10), content=content,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), mentions=[], images=images,
        )

    def test_register_skips_gemini_description_in_native_mode(self):
        image = self.image("unused")
        with patch.object(vision, "_describe") as describe:
            vision.register(image, channel_id=10)

        describe.assert_not_called()
        self.assertIsNone(image.description_task)
        self.assertIs(image, vision.get_image(image.image_id))

    def test_attached_image_becomes_image_block(self):
        turns = message_to_turn(self.message(1, [self.image("img1")]), attach_ids={"img1"})

        content = turns[0]["content"]
        self.assertEqual("[Dec 31, 4:00 PM] bushima: look\n[img1: image attached]", content[0]["text"])
        self.assertEqual({"type": "image", "data": base64.b64encode(b"png-bytes").decode(),
                          "mime_type": "image/png"}, content[1])

    def test_unattached_image_is_a_marker(self):
        turns = message_to_turn(self.message(1, [self.image("img1")]), attach_ids=set())

        self.assertEqual(1, len(turns[0]["content"]))
        self.assertIn("[img1: earlier image, not attached]", turns[0]["content"][0]["text"])
        self.assertNotIn("inspect_image", turns[0]["content"][0]["text"])

    def test_oversized_image_is_not_attached(self):
        with patch.object(vision, "NATIVE_IMAGE_MAX_BYTES", 4):
            turns = message_to_turn(self.message(1, [self.image("img1")]), attach_ids={"img1"})

        self.assertEqual(1, len(turns[0]["content"]))
        self.assertIn("not attached", turns[0]["content"][0]["text"])

    async def test_build_prompt_attaches_only_most_recent_images(self):
        context = [
            self.message(1, [self.image("img1"), self.image("img2")]),
            self.message(2, [self.image("img3")]),
        ]
        memory = SimpleNamespace(get_messages=lambda *args: context)
        with (
            patch.object(prompts, "NATIVE_IMAGE_LIMIT", 2),
            patch("src.prompts.load_system_prompt", return_value="{affection} {time}"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch.object(vision, "wait_for_descriptions") as wait,
        ):
            _, turns = await build_prompt(context[-1], memory=memory)

        wait.assert_not_called()
        attached = [block for turn in turns for block in turn["content"] if block["type"] == "image"]
        self.assertEqual(2, len(attached))
        self.assertIn("[img1: earlier image, not attached", turns[0]["content"][0]["text"])
        self.assertIn("[img2: image attached]", turns[0]["content"][0]["text"])
        self.assertIn("[img3: image attached]", turns[1]["content"][0]["text"])

    def test_request_carries_image_url_parts(self):
        turns = message_to_turn(self.message(1, [self.image("img1")]), attach_ids={"img1"})

        messages = _history_to_messages(turns)

        self.assertEqual([
            {"type": "text", "text": "[Dec 31, 4:00 PM] bushima: look\n[img1: image attached]"},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(b"png-bytes").decode()}},
        ], messages[0]["content"])

    def test_inspect_image_tool_is_not_offered(self):
        names = [tool["function"]["name"] for tool in _tool_definitions()]

        self.assertNotIn("inspect_image", names)
        self.assertIn("web_search", names)

    def test_text_only_turn_stays_a_string(self):
        messages = _history_to_messages(message_to_turn(self.message(1, []), attach_ids=set()))

        self.assertEqual("[Dec 31, 4:00 PM] bushima: look", messages[0]["content"])


class DescribeModeUnchangedTests(unittest.TestCase):
    def test_inspect_image_tool_is_offered(self):
        with patch.object(vision, "RESPONSE_IMAGE_MODE", "describe"):
            names = [tool["function"]["name"] for tool in _tool_definitions()]

        self.assertIn("inspect_image", names)

    def test_describe_mode_sends_description_text_only(self):
        image = StoredImage(attachment_id=1, filename="a.png", content_type="image/png", size=1,
                            cache_path="/tmp/unused-nabemono.png")
        image.image_id, image.description = "img5", "a dog"
        message = StoredMessage(id=1, attachments=[], author=SimpleNamespace(name="bushima"),
                                channel=SimpleNamespace(id=10), content="hi", created_at=None,
                                mentions=[], images=[image])

        with patch.object(vision, "RESPONSE_IMAGE_MODE", "describe"):
            messages = _history_to_messages(message_to_turn(message))

        self.assertEqual("bushima: hi\n[img5: a dog]", messages[0]["content"])



class LogRedactionTests(unittest.IsolatedAsyncioTestCase):
    def test_image_blocks_are_replaced_in_the_logged_copy(self):
        data = base64.b64encode(b"x" * 4096).decode()
        history = [{"type": "user_input", "content": [
            {"type": "text", "text": "[Dec 31, 4:00 PM] bushima: look"},
            {"type": "image", "data": data, "mime_type": "image/png"},
        ]}]

        logged = prompts.loggable(history)

        self.assertEqual("<image/png image, 4 KB, omitted from log>", logged[0]["content"][1]["data"])
        self.assertEqual("[Dec 31, 4:00 PM] bushima: look", logged[0]["content"][0]["text"])
        self.assertEqual(data, history[0]["content"][1]["data"])  # the real history is untouched

    def test_data_urls_are_replaced(self):
        url = "data:image/jpeg;base64," + base64.b64encode(b"y" * 2048).decode()

        logged = prompts.loggable({"type": "image_url", "image_url": {"url": url}})

        self.assertEqual("<image/jpeg image, 2 KB, omitted from log>", logged["image_url"]["url"])

    async def test_build_prompt_logs_no_image_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "big.png"
            path.write_bytes(b"z" * 50_000)
            image = StoredImage(attachment_id=1, filename="big.png", content_type="image/png",
                                size=50_000, cache_path=path)
            image.image_id = "img1"
            message = StoredMessage(
                id=1, attachments=[], author=SimpleNamespace(id=1, name="bushima"),
                channel=SimpleNamespace(id=10), content="look",
                created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), mentions=[], images=[image],
            )
            memory = SimpleNamespace(get_messages=lambda *args: [message])
            with (
                patch.object(vision, "RESPONSE_IMAGE_MODE", "native"),
                patch("src.prompts.load_system_prompt", return_value="{affection} {time}"),
                patch("src.prompts.load_affection", return_value="neutral"),
                patch("builtins.print") as printer,
            ):
                _, turns = await build_prompt(message, memory=memory)

        logged = " ".join(str(call.args[0]) for call in printer.call_args_list)
        self.assertIn("omitted from log", logged)
        self.assertNotIn(base64.b64encode(b"z" * 300).decode()[:100], logged)
        self.assertEqual("image", turns[0]["content"][1]["type"])  # the request still carries it


if __name__ == "__main__":
    unittest.main()
