"""Native image registry and inline prompt helpers for Gemini multimodal input."""

import base64
import itertools
from pathlib import Path

from src.config import NATIVE_IMAGE_MAX_BYTES

_ids = itertools.count(1)
# image_id -> StoredImage, for images still in short-term memory.
_registry = {}


def register(image, channel_id):
    """Assign a cached image a short id and register it while in short-term memory."""
    image.image_id = f"img{next(_ids)}"
    image.channel_id = channel_id
    _registry[image.image_id] = image
    return image


def unregister(image):
    image_id = getattr(image, "image_id", None)
    if image_id:
        _registry.pop(image_id, None)


def get_image(image_id):
    return _registry.get(str(image_id or "").strip())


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
