from __future__ import annotations

import json

from src.tool_registry import tool


@tool(
    description=(
        "Ask a vision model about the contents of an image from this channel's recent messages. "
        "Images appear in messages as [imgN: description]; use this when that description doesn't "
        "answer what the user is asking, such as reading small text, counting things, or checking a detail."
    ),
    parameters={
        "type": "object",
        "properties": {
            "image_id": {
                "type": "string",
                "description": "The image's id as shown in the message, such as 'img3'",
            },
            "question": {
                "type": "string",
                "description": "What to find out about the image, stated specifically",
            },
        },
        "required": ["image_id", "question"],
    },
    autonomy_allowed=True,
    exclude_in_native_vision=True,
)
async def inspect_image(original_message, image_id: str, question: str) -> str:
    print("[TOOL] inspect_image")
    from src import vision

    text = (question or "").strip()
    if not text:
        raise ValueError("question must not be empty")
    image = vision.get_image(image_id)
    # Only images from the channel being answered, so one channel's images
    # cannot be read from another.
    if image is None or image.channel_id != original_message.channel.id:
        return json.dumps(
            {
                "image_id": str(image_id),
                "found": False,
                "note": "No such image in this channel's recent messages. Use an id shown as [imgN: ...].",
            },
            ensure_ascii=False,
        )
    answer = await vision.ask_about_image(
        image.cache_path, image.content_type, text, max_tokens=1024, thinking_level="LOW"
    )
    return json.dumps(
        {"image_id": image.image_id, "found": True, "question": text, "answer": answer},
        ensure_ascii=False,
    )
