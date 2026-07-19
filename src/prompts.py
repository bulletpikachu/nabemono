import re
from pathlib import Path
from src.short_term_memory import MemoryManager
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


def clean_content(message):
    content = message.content

    for user in message.mentions:
        content = content.replace(f"<@{user.id}>", f"@{user.name}")
        content = content.replace(f"<@!{user.id}>", f"@{user.name}")

    return content


async def build_prompt(
    message,
    affection="neutral",
    memory: MemoryManager = None,
    long_term_memories=None,
):
    # CONTEXT
    system_prompt = load_system_prompt()
    context = memory.get_messages(message.channel.id, 10, False) if memory else []
    chat_history = []
    for message in context:
        chat_history.extend(message_to_turn(message))


    # LONG TERM MEMORY
    long_term_memory = "\n".join(
        [f"- {memory.content}" for memory in (long_term_memories or [])]
    )
    if not long_term_memory:
        long_term_memory = "- none"

    # TIME
    time_pacific = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()

    # BUILD PROMPT
    prompt = (
        system_prompt
        .replace("{long_term_memory}", long_term_memory)
        .replace(
            "{affection}",
            load_affection(affection).replace("{user}", message.author.name),
        )
        .replace("{time}", time_pacific)
    )

    # RETURN
    print(f"[PROMPT]: {prompt}")
    print(f"[CHAT HISTORY]: {chat_history}")
    return prompt, chat_history

def message_to_turn(message):
    if message.steps_dump:
        return message.steps_dump

    return [{
        "type": "user_input",
        "content": [{
            "type": "text",
            "text": f"{message.author.name}: {clean_content(message)}",
        }],
    }]
