"""Image understanding through a Gemini model.

The response model never sees pixels. Each cached image gets a generic text
description in the background as soon as it is stored, and prompts show that
description in the image's place. The inspect_image tool asks the same vision
model a specific question about one image when the description is not enough.
"""

import asyncio
import base64
import itertools
from pathlib import Path

from src import gemini
from src.config import (
    GEMINI_VISION_MODEL,
    NATIVE_IMAGE_MAX_BYTES,
    RESPONSE_IMAGE_MODE,
    VISION_DESCRIPTION_TIMEOUT,
)

# Gemini caps a request's inline data at 20 MB.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
DESCRIBE_PROMPT = (
    "Describe this image for someone who cannot see it, in 2-4 sentences. "
    "Say what it shows, the setting, and any people, objects, or actions. "
    "Transcribe any visible text exactly. Do not speculate beyond what is visible."
)
UNAVAILABLE = "description unavailable"

_ids = itertools.count(1)
# image_id -> StoredImage, for images still in short-term memory.
_registry = {}


def _image_part(path, mime_type):
    from google.genai import types

    image_bytes = Path(path).read_bytes()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"image is {len(image_bytes) // 1024} KB, above the "
            f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB vision limit"
        )
    return types.Part.from_bytes(data=image_bytes, mime_type=mime_type or "image/png")


async def ask_about_image(path, mime_type, prompt, *, client=None, max_tokens=512, thinking_level="MINIMAL"):
    """Send one image and a prompt to the vision model and return its answer."""
    return await gemini.generate_text(
        GEMINI_VISION_MODEL,
        [_image_part(path, mime_type), prompt],
        max_output_tokens=max_tokens,
        thinking_level=thinking_level,
        client_=client,
    )


def native_mode():
    return RESPONSE_IMAGE_MODE == "native"


def register(image, channel_id):
    """Give a cached image a short id and, in describe mode, start describing it in the background."""
    image.image_id = f"img{next(_ids)}"
    image.channel_id = channel_id
    image.description = None
    _registry[image.image_id] = image
    if not native_mode():
        image.description_task = asyncio.create_task(_describe(image))
    return image


async def _describe(image):
    try:
        description = await ask_about_image(
            image.cache_path, image.content_type, DESCRIBE_PROMPT
        )
        image.description = description or UNAVAILABLE
        print(f"[VISION]: {image.image_id} described")
    except Exception as error:
        print(f"[VISION ERROR]: describe {image.image_id}: {error}")
        image.description = UNAVAILABLE
    return image.description


def unregister(image):
    image_id = getattr(image, "image_id", None)
    if image_id:
        _registry.pop(image_id, None)
    task = getattr(image, "description_task", None)
    if task is not None and not task.done():
        task.cancel()


def get_image(image_id):
    return _registry.get(str(image_id or "").strip())


async def wait_for_descriptions(images, timeout=None):
    """Wait, up to timeout seconds in total, for pending descriptions."""
    tasks = [
        task
        for task in (getattr(image, "description_task", None) for image in images)
        if task is not None and not task.done()
    ]
    if not tasks:
        return
    timeout = VISION_DESCRIPTION_TIMEOUT if timeout is None else timeout
    done, pending = await asyncio.wait(tasks, timeout=timeout)
    if pending:
        print(f"[VISION]: {len(pending)} description(s) still pending after {timeout}s")


def image_block(image):
    """The image itself as a prompt content block, or None if it can't be attached."""
    try:
        image_bytes = Path(image.cache_path).read_bytes()
    except OSError as error:
        print(f"[VISION ERROR]: can't attach {getattr(image, 'image_id', '?')}: {error}")
        return None
    if len(image_bytes) > NATIVE_IMAGE_MAX_BYTES:
        return None
    return {
        "type": "image",
        "data": base64.b64encode(image_bytes).decode("ascii"),
        "mime_type": image.content_type or "image/png",
    }


def native_placeholder(image, attached):
    image_id = getattr(image, "image_id", None) or "image"
    if attached:
        return f"[{image_id}: image attached]"
    return f"[{image_id}: earlier image, not attached]"


def image_placeholder(image):
    """The text shown to the response model in place of an image."""
    image_id = getattr(image, "image_id", None) or "image"
    description = getattr(image, "description", None)
    if not description:
        description = "still being described" if getattr(image, "description_task", None) else UNAVAILABLE
    return f"[{image_id}: {description}]"
