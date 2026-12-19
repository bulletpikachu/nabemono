import re
from pathlib import Path
from src.short_term_memory import MemoryManager
from src import vision
from src.config import NATIVE_IMAGE_LIMIT, OLD_TOOL_RESULT_MAX_CHARS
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


def load_interrupt_check():
    return load_prompt_file(PROMPTS_PATH / "interrupt_check.txt")


def load_reaction_decision():
    return load_prompt_file(PROMPTS_PATH / "reaction_decision.txt")


_TURN_CONTEXT_TAG = re.compile(r"</?turn_context>", re.IGNORECASE)


def clean_content(message):
    content = message.content

    for user in message.mentions:
        content = content.replace(f"<@{user.id}>", f"@{user.name}")
        content = content.replace(f"<@!{user.id}>", f"@{user.name}")

    return _TURN_CONTEXT_TAG.sub("", content)


def _omitted(size_chars, mime_type=None):
    kb = size_chars * 3 // 4 // 1024  # base64 is 4 characters per 3 bytes
    return f"<{mime_type + ' ' if mime_type else ''}image, {kb} KB, omitted from log>"


def loggable(value):
    """A copy of value safe to print: image data and long signatures are replaced with placeholders."""
    if isinstance(value, dict):
        if value.get("type") == "image" and isinstance(value.get("data"), str):
            return {**value, "data": _omitted(len(value["data"]), value.get("mime_type"))}
        out = {}
        for key, item in value.items():
            if key in {"thought_signature", "signature"} and isinstance(item, str) and len(item) > 64:
                out[key] = f"<signature, {len(item)} chars, omitted from log>"
            else:
                out[key] = loggable(item)
        return out
    if isinstance(value, list):
        return [loggable(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value[:100]:
        mime_type = value[5:value.index(";")]
        return _omitted(len(value) - value.index(",") - 1, mime_type)
    return value


PACIFIC = ZoneInfo("America/Los_Angeles")
# Longest quote of a replied-to or target message shown in a prompt.
QUOTE_MAX_CHARS = 300


def _pacific(moment):
    if not isinstance(moment, datetime):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(PACIFIC)


def _clock(moment):
    return f"{moment.hour % 12 or 12}:{moment:%M} {'AM' if moment.hour < 12 else 'PM'}"


def format_current_time(moment):
    """The current time as the system prompt states it, e.g. Thursday, November 27, 2026, 10:12 PM PST."""
    moment = _pacific(moment)
    return f"{moment:%A, %B} {moment.day}, {moment.year}, {_clock(moment)} {moment.tzname()}"


def message_stamp(moment):
    """A message's timestamp in Pacific time, e.g. [Nov 27, 10:12 PM]. Absolute, so a
    message's text stays the same from one request to the next."""
    moment = _pacific(moment)
    if moment is None:
        return ""
    return f"[{moment:%b} {moment.day}, {_clock(moment)}]"


def speaker_label(author):
    """How a message's author is named in prompts: username, then display name when it
    differs, then [bot] for bot accounts."""
    name = getattr(author, "name", None) or "unknown"
    display = getattr(author, "display_name", None)
    label = f"{name} ({display})" if isinstance(display, str) and display and display != name else name
    if getattr(author, "bot", False) is True:
        label += " [bot]"
    return label


def _quote(text):
    text = " ".join((text or "").split())
    if len(text) > QUOTE_MAX_CHARS:
        text = text[:QUOTE_MAX_CHARS].rstrip() + "..."
    return text


def _own_user(message):
    """nabemono's own user in message's guild or DM, if the message object knows it."""
    guild = getattr(message, "guild", None)
    if guild is not None:
        return getattr(guild, "me", None)
    return getattr(getattr(message, "channel", None), "me", None)


def reply_context_text(replied_message, message=None):
    """Describe the message that message replies to, e.g. replying to alice: "...".
    replied_message is the Discord message replied to (None, or one without text, gives None)."""
    content = getattr(replied_message, "content", None)
    if not isinstance(content, str) or not content.strip():
        return None
    author = getattr(replied_message, "author", None)
    me = _own_user(message) if message is not None else None
    if author is not None and me is not None and getattr(author, "id", None) == getattr(me, "id", object()):
        who = "your message"
    else:
        who = speaker_label(author) if author is not None else "a message"
    return f'replying to {who}: "{_quote(content)}"'


def message_header(message):
    """The start of a message's line: timestamp, speaker, and what it replies to."""
    stamp = message_stamp(getattr(message, "created_at", None))
    header = f"{stamp} {speaker_label(message.author)}" if stamp else speaker_label(message.author)
    reply_context = getattr(message, "reply_context", None)
    if reply_context:
        header += f" ({reply_context})"
    return header


def _join_target_note(message, context):
    """For a join: which message nabemono is answering, and that later ones are context."""
    target = f"{message_header(message)}: {_quote(clean_content(message))}"
    ids = [context_message.id for context_message in context]
    later = len(ids) - ids.index(message.id) - 1 if message.id in ids else 0
    note = f"the message you're replying to:\n{target}"
    if later > 0:
        note += (
            f"\n{later} message{'s' if later > 1 else ''} came after it in the chat. "
            f"{'they are' if later > 1 else 'it is'} context; your reply answers the message above."
        )
    return note


def _has_reply_steps(message):
    return any(step.get("type") != "user_input" for step in getattr(message, "steps_dump", None) or [])


def _result_text(result):
    if isinstance(result, list):
        return "".join(block.get("text", "") for block in result if block.get("type") == "text")
    return str(result or "")


def trim_tool_result(step, max_chars=None):
    """step, with a long tool result replaced by a short note. Returns a copy;
    the stored step is never changed. Other steps come back as they are."""
    max_chars = OLD_TOOL_RESULT_MAX_CHARS if max_chars is None else max_chars
    if step.get("type") != "function_result":
        return step
    text = _result_text(step.get("result"))
    if len(text) <= max_chars:
        return step
    note = (
        f"[earlier {step.get('name') or 'tool'} result, {len(text)} characters, omitted. "
        "call the tool again if you need it]"
    )
    return {**step, "result": [{"type": "text", "text": note}]}


_PLACEHOLDER = re.compile(r"\{(\w+)\}")
# Always filled, so they never decide whether a paragraph is dropped.
_ALWAYS_SET = {"time", "user"}

TURN_CONTEXT_TEMPLATE = """current time: {time}

how you feel about {user} (built up from how they've treated you over time; it only applies to them):
{affection}

{autonomy}

{target}"""


def render_template(template, values):
    """Fill template's {placeholders} from values. A paragraph (text between blank
    lines) is dropped when the optional placeholders in it all came out empty, so
    a header written next to {affection} goes away with it. Unknown {names} are left alone."""
    paragraphs = []
    for paragraph in re.split(r"\n[ \t]*\n", template.strip()):
        optional = [name for name in _PLACEHOLDER.findall(paragraph)
                    if name in values and name not in _ALWAYS_SET]
        if optional and not any(values[name] for name in optional):
            continue
        paragraphs.append(_PLACEHOLDER.sub(
            lambda match: str(values[match.group(1)]) if match.group(1) in values else match.group(0),
            paragraph,
        ))
    return "\n\n".join(paragraphs)


async def build_prompt(
    message,
    affection="neutral",
    memory: MemoryManager = None,
    autonomous=False,
    *,
    anchor_message=None,
    exclude_message_ids=None,
):
    # CONTEXT
    system_prompt = load_system_prompt()
    anchor = anchor_message or message
    context = list(memory.get_messages(message.channel.id)) if memory else []
    if exclude_message_ids:
        keep_ids = {message.id, anchor.id}
        excluded = set(exclude_message_ids) - keep_ids
        if excluded:
            context = [m for m in context if m.id not in excluded]
    anchor_index = next((i for i, m in enumerate(context) if m.id == anchor.id), None)
    if anchor_index is not None and anchor_index < len(context) - 1:
        has_later_answer = any(_has_reply_steps(m) for m in context[anchor_index + 1 :])
        if autonomous not in ("join", True) and not has_later_answer:
            context = context[: anchor_index + 1]
    await _ensure_reply_context(message, context)
    if anchor is not message:
        await _ensure_reply_context(anchor, context)
    context_images = [
        image for context_message in context for image in getattr(context_message, "images", [])
    ]
    if vision.native_mode():
        # Keep all non-detached images inline during a watermark cycle; older
        # surviving images are marked inline_detached on watermark compaction
        # so the prompt prefix stays cacheable.
        if NATIVE_IMAGE_LIMIT > 0:
            attach_ids = {
                image.image_id
                for image in context_images
                if not getattr(image, "inline_detached", False)
            }
        else:
            attach_ids = set()
    else:
        attach_ids = None
        await vision.wait_for_descriptions(context_images)
    chat_history = []
    for context_message in context:
        chat_history.extend(message_to_turn(context_message, attach_ids))

    # BUILD PROMPT
    # Keep system_prompt 100% static for Gemini prefix caching; append per-turn
    # dynamic metadata as a trailing <turn_context> block at the end of contents.
    user = message.author.name
    autonomy_note = ""
    target = ""
    if autonomous:
        # "reply": someone talked to nabemono without an @-mention; "join" (or True): it joined uninvited.
        autonomy_note = load_autonomy_reply_note() if autonomous == "reply" else load_autonomy_note()
        if autonomous != "reply":
            target = _join_target_note(message, context)
    elif anchor_index is not None and anchor_index < len(context) - 1:
        target = _join_target_note(message, context)
    turn_context_body = render_template(TURN_CONTEXT_TEMPLATE, {
        "time": format_current_time(datetime.now(timezone.utc)),
        "user": user,
        "affection": load_affection(affection).replace("{user}", user).strip(),
        "autonomy": autonomy_note.replace("{user}", user).strip(),
        "target": target,
    })
    chat_history.append({
        "type": "user_input",
        "content": [{"type": "text", "text": f"<turn_context>\n{turn_context_body}\n</turn_context>"}],
    })
    prompt = system_prompt.strip()

    # RETURN
    print(f"[PROMPT]: {prompt}")
    print(f"[CHAT HISTORY]: {loggable(chat_history)}")
    return prompt, chat_history


async def _ensure_reply_context(message, context):
    """Give the message being answered its reply context when storing it couldn't
    (Discord didn't include the replied-to message, so it has to be fetched)."""
    stored = next((m for m in context if m.id == message.id), None)
    if getattr(stored, "reply_context", None) or getattr(message, "reply_context", None):
        return
    reply_context = await replied_message_context(message)
    if reply_context:
        for target in (stored, message):
            if target is not None:
                try:
                    target.reply_context = reply_context
                except AttributeError:
                    pass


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

    return reply_context_text(replied_message, message)


def message_to_turn(message, attach_ids=None):
    """Build a message's user turn, followed by nabemono's saved reply and tool steps for it.

    The user turn is always rebuilt from the message (timestamp, speaker, reply
    context, image text), never taken from steps_dump, so every request shows it
    the same way.

    attach_ids is None in describe mode: each image becomes its Gemini
    description. In native mode it holds the ids of the images to attach as
    image blocks; any other image becomes a marker the inspect_image tool takes.
    """
    images = getattr(message, "images", [])
    files = getattr(message, "files", None) or []
    saved_steps = [
        step for step in (message.steps_dump or []) if step.get("type") != "user_input"
    ]

    text = f"{message_header(message)}: {clean_content(message)}"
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
    if files:
        from src import attachments as attachment_registry

        for stored_file in files:
            placeholders.append(attachment_registry.file_placeholder(stored_file))
    if placeholders:
        text = "\n".join([text, *placeholders])

    return [{
        "type": "user_input",
        "content": [{"type": "text", "text": text}, *blocks],
    }, *saved_steps]
