import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src import gemini, vision
from src.short_term_memory import MemoryManager, StoredImage
from src.tools import available_functions, inspect_image


def fake_client(answer="a red square"):
    generate = AsyncMock(return_value=SimpleNamespace(text=answer))
    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))), generate


class VisionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # These cover describe mode; don't let a local .env's RESPONSE_IMAGE_MODE change that.
        describe = patch.object(vision, "RESPONSE_IMAGE_MODE", "describe")
        describe.start()
        self.addCleanup(describe.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "red.png"
        self.path.write_bytes(b"png-bytes")
        vision._registry.clear()

    async def asyncTearDown(self):
        vision._registry.clear()
        self.temp_dir.cleanup()

    def make_image(self):
        return StoredImage(
            attachment_id=1,
            filename="red.png",
            content_type="image/png",
            size=9,
            cache_path=self.path,
        )

    async def test_ask_sends_image_bytes_and_prompt_to_gemini_vision_model(self):
        client, generate = fake_client()

        answer = await vision.ask_about_image(self.path, "image/png", "what is it?", client=client)

        self.assertEqual("a red square", answer)
        kwargs = generate.await_args.kwargs
        self.assertEqual(vision.GEMINI_VISION_MODEL, kwargs["model"])
        image_part, prompt = kwargs["contents"]
        self.assertEqual(b"png-bytes", image_part.inline_data.data)
        self.assertEqual("image/png", image_part.inline_data.mime_type)
        self.assertEqual("what is it?", prompt)
        self.assertEqual(512, kwargs["config"].max_output_tokens)
        self.assertEqual("MINIMAL", kwargs["config"].thinking_config.thinking_level.name)

    async def test_empty_gemini_text_becomes_empty_string(self):
        client, generate = fake_client(None)

        self.assertEqual("", await vision.ask_about_image(self.path, "image/png", "x", client=client))

    async def test_rejects_images_over_size_limit(self):
        with patch.object(vision, "MAX_IMAGE_BYTES", 4):
            with self.assertRaises(ValueError):
                await vision.ask_about_image(self.path, "image/png", "x", client=fake_client()[0])

    async def test_register_describes_in_background_and_assigns_id(self):
        client, _ = fake_client("a red square on white")
        with patch.object(gemini, "client", return_value=client), patch("builtins.print"):
            image = vision.register(self.make_image(), channel_id=10)
            await vision.wait_for_descriptions([image], timeout=5)

        self.assertRegex(image.image_id, r"^img\d+$")
        self.assertIs(image, vision.get_image(image.image_id))
        self.assertEqual("a red square on white", image.description)
        self.assertEqual(f"[{image.image_id}: a red square on white]", vision.image_placeholder(image))

    async def test_describe_failure_marks_description_unavailable(self):
        client, create = fake_client()
        create.side_effect = RuntimeError("gemini down")
        with patch.object(gemini, "client", return_value=client), patch("builtins.print"):
            image = vision.register(self.make_image(), channel_id=10)
            await vision.wait_for_descriptions([image], timeout=5)

        self.assertEqual(vision.UNAVAILABLE, image.description)

    async def test_wait_gives_up_after_timeout(self):
        never = asyncio.Event()

        async def slow(*args, **kwargs):
            await never.wait()

        with patch.object(vision, "ask_about_image", side_effect=slow), patch("builtins.print"):
            image = vision.register(self.make_image(), channel_id=10)
            await vision.wait_for_descriptions([image], timeout=0.05)

        self.assertIsNone(image.description)
        self.assertIn("still being described", vision.image_placeholder(image))
        vision.unregister(image)

    async def test_memory_manager_registers_and_unregisters_images(self):
        client, _ = fake_client()
        attachment = SimpleNamespace(
            id=55, filename="red.png", content_type="image/png", size=9,
            read=AsyncMock(return_value=b"png-bytes"),
        )
        channel = SimpleNamespace(id=10)
        message = SimpleNamespace(
            id=1, attachments=[attachment], author=SimpleNamespace(name="a"), channel=channel,
            content="look", created_at=None, mentions=[],
        )
        memory = MemoryManager(max_messages=1, image_cache_dir=self.temp_dir.name, describe_images=True)
        with patch.object(gemini, "client", return_value=client), patch("builtins.print"):
            await memory.add_message(message)
            image = memory.get_messages(10)[0].images[0]
            await vision.wait_for_descriptions([image], timeout=5)
            self.assertIs(image, vision.get_image(image.image_id))
            memory.clear()

        self.assertIsNone(vision.get_image(image.image_id))

    async def test_memory_manager_skips_descriptions_when_disabled(self):
        attachment = SimpleNamespace(
            id=55, filename="red.png", content_type="image/png", size=9,
            read=AsyncMock(return_value=b"png-bytes"),
        )
        message = SimpleNamespace(
            id=1, attachments=[attachment], author=SimpleNamespace(name="a"),
            channel=SimpleNamespace(id=10), content="look", created_at=None, mentions=[],
        )
        memory = MemoryManager(image_cache_dir=self.temp_dir.name)
        with patch.object(vision, "register") as register:
            await memory.add_message(message)

        register.assert_not_called()


class InspectImageToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        path = Path(self.temp_dir.name) / "sign.png"
        path.write_bytes(b"png-bytes")
        self.image = StoredImage(
            attachment_id=1, filename="sign.png", content_type="image/png", size=9, cache_path=path,
        )
        self.image.image_id = "img42"
        self.image.channel_id = 10
        vision._registry.clear()
        vision._registry["img42"] = self.image

    async def asyncTearDown(self):
        vision._registry.clear()
        self.temp_dir.cleanup()

    def message(self, channel_id=10):
        return SimpleNamespace(channel=SimpleNamespace(id=channel_id))

    async def test_answers_specific_question_about_image(self):
        with (
            patch.object(vision, "ask_about_image", AsyncMock(return_value="It says OPEN")) as ask,
            patch("builtins.print"),
        ):
            result = json.loads(await inspect_image(self.message(), "img42", "What does the sign say?"))

        self.assertEqual({"image_id": "img42", "found": True, "question": "What does the sign say?",
                          "answer": "It says OPEN"}, result)
        self.assertEqual("What does the sign say?", ask.await_args.args[2])

    async def test_refuses_image_from_another_channel(self):
        with patch.object(vision, "ask_about_image", AsyncMock()) as ask, patch("builtins.print"):
            result = json.loads(await inspect_image(self.message(channel_id=99), "img42", "what?"))

        self.assertFalse(result["found"])
        ask.assert_not_awaited()

    async def test_unknown_image_id(self):
        with patch("builtins.print"):
            result = json.loads(await inspect_image(self.message(), "img999", "what?"))

        self.assertFalse(result["found"])

    async def test_empty_question_is_an_error(self):
        with patch("builtins.print"), self.assertRaises(ValueError):
            await inspect_image(self.message(), "img42", "  ")

    def test_tool_is_registered(self):
        self.assertIs(inspect_image, available_functions["inspect_image"])


if __name__ == "__main__":
    unittest.main()
