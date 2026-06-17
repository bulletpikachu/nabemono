import re
from pathlib import Path
from src.memory import MemoryManager
from src.affection import affection_check, get_users, get_affection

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

def load_reminder_classifier():
    return load_prompt_file(PROMPTS_PATH / "reminder.txt")

def load_affection(affection):
    return load_prompt_file(AFFECTIONS_PATH / f"{affection}.txt")

def load_third_party_affection(affection):
    return load_prompt_file(AFFECTIONS_PATH / "third_party_affections" / f"{affection}.txt")


def clean_content(message):
    content = message.content

    for user in message.mentions:
        content = content.replace(f"<@{user.id}>", f"@{user.name}")
        content = content.replace(f"<@!{user.id}>", f"@{user.name}")

    return content

def check_for_users(message):
    users = get_users()
    mentioned_users = set()
    for user in message.mentions:
        if user in users:
            mentioned_users.add(user.name.lower())
    for user in users:
        if re.search(rf"\b{re.escape(user)}\b", message.content, re.IGNORECASE):
            mentioned_users.add(user.lower())

    return list(mentioned_users)

async def build_prompt(
    message,
    affection="neutral",
    memory: MemoryManager = None,
    long_term_memories=None,
):
    system_prompt = load_system_prompt()
    context = memory.get_messages(message.channel.id, 10, True) if memory else []
    chat_history = "\n".join(
        [f"{message.author.name}: {clean_content(message)}" for message in context]
    )
    long_term_memory = "\n".join(
        [f"- {memory.content}" for memory in (long_term_memories or [])]
    )
    if not long_term_memory:
        long_term_memory = "- none"

    third_party_affection = ""
    users = check_for_users(message)
    for user in users:
        user_affection = affection_check(get_affection(user))
        third_party_affection += (
            f"{load_third_party_affection(user_affection).replace('{user}', user)}\n"
        )

    prompt = (
        system_prompt
        .replace("{chat_history}", chat_history)
        .replace("{long_term_memory}", long_term_memory)
        .replace(
            "{affection}",
            load_affection(affection).replace("{user}", message.author.name),
        )
        .replace("{third_party_affection}", third_party_affection)
    )

    print(f"[PROMPT]: {prompt}")
    print(f"{message.author.name}: {clean_content(message)}\n")
    return prompt, (f"{message.author.name}: {clean_content(message)}"), message
