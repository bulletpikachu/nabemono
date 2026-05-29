import re
from pathlib import Path
from src.memory import MemoryManager

PROMPTS_PATH = Path("prompts")
AFFECTIONS_PATH = PROMPTS_PATH / "affections"


def load_prompt_file(path):
    return Path(path).read_text(encoding="utf-8")


def load_system_prompt():
    return load_prompt_file(PROMPTS_PATH / "system_prompt.txt")


def load_intent_classifier():
    return load_prompt_file(PROMPTS_PATH / "intent.txt")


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


async def build_prompt(message, affection="neutral", memory: MemoryManager = None):
    system_prompt = load_system_prompt()
    context = memory.get_messages(message.channel.id, 10, True) if memory else []
    chat_history = "\n".join(
        [f"{message.author.name}: {clean_content(message)}" for message in context]
    )

    prompt = (
        system_prompt
        .replace("{chat_history}", chat_history)
        .replace(
            "{affection}",
            load_affection(affection).replace("{user}", message.author.name),
        )
    )

    print(f"[PROMPT]: {prompt}")
    print(f"{message.author.name}: {clean_content(message)}\n")
    return prompt, (f"{message.author.name}: {clean_content(message)}")