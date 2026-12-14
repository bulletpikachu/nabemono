import base64
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import prompts, vision
from src.prompts import build_prompt, message_to_turn
from src.response import _history_to_contents, _tool_declarations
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

    async def test_build_prompt_attaches_non_detached_images_and_marks_detached(self):
        img1 = self.image("img1")
        img1.inline_detached = True
        context = [
            self.message(1, [img1, self.image("img2")]),
            self.message(2, [self.image("img3")]),
        ]
        memory = SimpleNamespace(get_messages=lambda *args: context)
        with (
            patch.object(prompts, "NATIVE_IMAGE_LIMIT", 2),
            patch("src.prompts.load_system_prompt", return_value="static persona"),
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

    async def test_build_prompt_keeps_images_attached_mid_cycle(self):
        context = [
            self.message(1, [self.image("img1"), self.image("img2")]),
            self.message(2, [self.image("img3")]),
        ]
        memory = SimpleNamespace(get_messages=lambda *args: context)
        with (
            patch.object(prompts, "NATIVE_IMAGE_LIMIT", 2),
            patch("src.prompts.load_system_prompt", return_value="static persona"),
            patch("src.prompts.load_affection", return_value="neutral"),
            patch.object(vision, "wait_for_descriptions") as wait,
        ):
            _, turns = await build_prompt(context[-1], memory=memory)

        wait.assert_not_called()
        attached = [block for turn in turns for block in turn["content"] if block["type"] == "image"]
        self.assertEqual(3, len(attached))

    def test_request_carries_inline_image_parts(self):
        turns = message_to_turn(self.message(1, [self.image("img1")]), attach_ids={"img1"})

        contents = _history_to_contents(turns)

        self.assertEqual(1, len(contents))
        self.assertEqual("user", contents[0].role)
        self.assertEqual(
            "[Dec 31, 4:00 PM] bushima: look\n[img1: image attached]",
            contents[0].parts[0].text,
        )
        self.assertEqual(b"png-bytes", contents[0].parts[1].inline_data.data)
        self.assertEqual("image/png", contents[0].parts[1].inline_data.mime_type)

    def test_inspect_image_tool_is_not_offered(self):
        names = [decl.name for decl in _tool_declarations()]

        self.assertNotIn("inspect_image", names)
        self.assertIn("web_search", names)

    def test_text_only_turn_stays_a_single_text_part(self):
        contents = _history_to_contents(message_to_turn(self.message(1, []), attach_ids=set()))

        self.assertEqual(1, len(contents))
        self.assertEqual("user", contents[0].role)
        self.assertEqual(1, len(contents[0].parts))
        self.assertEqual("[Dec 31, 4:00 PM] bushima: look", contents[0].parts[0].text)


class DescribeModeUnchangedTests(unittest.TestCase):
    def test_inspect_image_tool_is_offered(self):
        with patch.object(vision, "RESPONSE_IMAGE_MODE", "describe"):
            names = [decl.name for decl in _tool_declarations()]

        self.assertIn("inspect_image", names)

    def test_describe_mode_sends_description_text_only(self):
        image = StoredImage(attachment_id=1, filename="a.png", content_type="image/png", size=1,
                            cache_path="/tmp/unused-nabemono.png")
        image.image_id, image.description = "img5", "a dog"
        message = StoredMessage(id=1, attachments=[], author=SimpleNamespace(name="bushima"),
                                channel=SimpleNamespace(id=10), content="hi", created_at=None,
                                mentions=[], images=[image])

        with patch.object(vision, "RESPONSE_IMAGE_MODE", "describe"):
            contents = _history_to_contents(message_to_turn(message))

        self.assertEqual(1, len(contents))
        self.assertEqual(1, len(contents[0].parts))
        self.assertEqual("bushima: hi\n[img5: a dog]", contents[0].parts[0].text)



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

    def test_thought_signatures_are_redacted_in_the_logged_copy(self):
        sig1 = "A" * 120
        sig2 = "B" * 96
        history = [
            {"type": "thought", "summary": [{"type": "text", "text": "thinking"}], "signature": sig1},
            {"type": "function_call", "name": "web_search", "arguments": {}, "thought_signature": sig2},
        ]

        logged = prompts.loggable(history)

        self.assertEqual("<signature, 120 chars, omitted from log>", logged[0]["signature"])
        self.assertEqual("<signature, 96 chars, omitted from log>", logged[1]["thought_signature"])
        self.assertEqual(sig1, history[0]["signature"])
        self.assertEqual(sig2, history[1]["thought_signature"])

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
