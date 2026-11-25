import re
from pathlib import Path
from src.short_term_memory import MemoryManager
from src import vision
from src.config import NATIVE_IMAGE_LIMIT
from src.affection import affection_check, get_users, get_affection
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

PROMPTS_PATH = Path("prompts")
AFFECTIONS_PATH = PROMPTS_PATH / "affections"


def load_prompt_file(path):
    return Path(path).read_text(encoding="utf-8")


def load_system_prompt():
    return load_prompt_file(PROMPTS_PATH / "system_prompt.txt")

def load_affection_classifier():
    return load_prompt_file(PROMPTS_PATH / "affection.txt")

def load_affection(affection):
    return load_prompt_file(AFFECTIONS_PATH / f"{affection}.txt")

def load_autonomy_decision():
    return load_prompt_file(PROMPTS_PATH / "autonomy_decision.txt")

def load_autonomy_note():
    return load_prompt_file(PROMPTS_PATH / "autonomy_note.txt")

def load_autonomy_reply_check():
    return load_prompt_file(PROMPTS_PATH / "autonomy_reply_check.txt")

def load_autonomy_reply_note():
    return load_prompt_file(PROMPTS_PATH / "autonomy_reply_note.txt")


def clean_content(message):
    content = message.content

    for user in message.mentions:
        content = content.replace(f"<@{user.id}>", f"@{user.name}")
        content = content.replace(f"<@!{user.id}>", f"@{user.name}")

    return content


def _omitted(size_chars, mime_type=None):
    kb = size_chars * 3 // 4 // 1024  # base64 is 4 characters per 3 bytes
    return f"<{mime_type + ' ' if mime_type else ''}image, {kb} KB, omitted from log>"


def loggable(value):
    """A copy of value safe to print: image data is replaced with a short placeholder."""
    if isinstance(value, dict):
        if value.get("type") == "image" and isinstance(value.get("data"), str):
            return {**value, "data": _omitted(len(value["data"]), value.get("mime_type"))}
        return {key: loggable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [loggable(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value[:100]:
        mime_type = value[5:value.index(";")]
        return _omitted(len(value) - value.index(",") - 1, mime_type)
    return value


async def build_prompt(
    message,
    affection="neutral",
    memory: MemoryManager = None,
    autonomous=False,
):
    # CONTEXT
    system_prompt = load_system_prompt()
    context = memory.get_messages(message.channel.id, 10, False) if memory else []
    reply_context = await replied_message_context(message)
    context_images = [
        image for context_message in context for image in getattr(context_message, "images", [])
    ]
    if vision.native_mode():
        # Attach only the most recent images; older ones stay as id markers.
        attach_ids = {image.image_id for image in context_images[-NATIVE_IMAGE_LIMIT:]} if NATIVE_IMAGE_LIMIT > 0 else set()
    else:
        attach_ids = None
        await vision.wait_for_descriptions(context_images)
    chat_history = []
    for context_message in context:
        turns = message_to_turn(context_message, attach_ids)
        if (
            reply_context
            and context_message.id == message.id
            and turns
            and turns[0].get("type") == "user_input"
        ):
            content = turns[0].get("content") or []
            text_block = next(
                (block for block in content if block.get("type") == "text"),
                None,
            )
            if text_block:
                text_block["text"] = f"{reply_context}\n{text_block['text']}"
        chat_history.extend(turns)


    # TIME
    time_pacific = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()

    # BUILD PROMPT
    prompt = (
        system_prompt
        .replace(
            "{affection}",
            load_affection(affection).replace("{user}", message.author.name),
        )
        .replace("{time}", time_pacific)
    )
    if autonomous:
        # "reply": someone talked to nabemono without an @-mention; "join" (or True): it joined uninvited.
        note = load_autonomy_reply_note() if autonomous == "reply" else load_autonomy_note()
        prompt += "\n\n" + note.strip().replace("{user}", message.author.name)

    # RETURN
    print(f"[PROMPT]: {prompt}")
    print(f"[CHAT HISTORY]: {loggable(chat_history)}")
    return prompt, chat_history


async def replied_message_context(message):
    reference = getattr(message, "reference", None)
    if not reference:
        return None

    replied_message = getattr(reference, "resolved", None)
    if replied_message is None and getattr(reference, "message_id", None):
        try:
            replied_message = await message.channel.fetch_message(reference.message_id)
        except Exception as error:
            print(f"[REPLY CONTEXT ERROR]: {error}")
            return None

    replied_content = getattr(replied_message, "content", "").strip()
    if not replied_content:
        return None

    return f'[REPLIED TO MESSAGE: "{replied_content}"]'


def message_to_turn(message, attach_ids=None):
    """Build a message's user turn.

    attach_ids is None in describe mode: each image becomes its Gemini
    description. In native mode it holds the ids of the images to attach as
    image blocks; any other image becomes a marker the inspect_image tool takes.
    """
    images = getattr(message, "images", [])
    if message.steps_dump and not images:
        return message.steps_dump
    # A message with images rebuilds its user turn (image descriptions and
    # attachments change between requests), then keeps the saved reply and tool
    # steps after it, so nabemono still remembers what it did for that message.
    saved_steps = [
        step for step in (message.steps_dump or []) if step.get("type") != "user_input"
    ]

    text = f"{message.author.name}: {clean_content(message)}"
    placeholders = []
    blocks = []
    for image in images:
        if attach_ids is None:
            placeholders.append(vision.image_placeholder(image))
            continue
        block = vision.image_block(image) if image.image_id in attach_ids else None
        placeholders.append(vision.native_placeholder(image, attached=block is not None))
        if block is not None:
            blocks.append(block)
    if placeholders:
        text = "\n".join([text, *placeholders])

    return [{
        "type": "user_input",
        "content": [{"type": "text", "text": text}, *blocks],
    }, *saved_steps]
