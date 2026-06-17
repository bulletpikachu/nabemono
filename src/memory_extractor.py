import json

from groq import Groq

from src.config import GROQ_API_KEY, MEMORY_EXTRACT_MODEL, MEMORY_MIN_IMPORTANCE
from src.prompts import clean_content


groq_client = None


EXTRACTION_SYSTEM_PROMPT = """
You extract durable long-term memories for a chatbot.

Store only explicit facts that may help future conversations:
- stable user preferences
- stable user identity facts
- direct requests to remember something
- durable decisions or commitments

Do not store:
- jokes, insults, commands, or random chatter
- temporary feelings or one-off events
- private secrets, credentials, or sensitive personal data
- anything uncertain or inferred too aggressively

Return only JSON with this shape:
{"should_store": true, "memory": "short third-person fact", "importance": 1}

Use importance 1 for ordinary useful facts, 2 for direct "remember this" requests,
and 3 only for highly important durable preferences.
""".strip()


def _parse_extraction(content):
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    if not data.get("should_store"):
        return None

    memory = str(data.get("memory", "")).strip()
    if not memory:
        return None

    try:
        importance = int(data.get("importance", 1))
    except (TypeError, ValueError):
        importance = 1

    if importance < MEMORY_MIN_IMPORTANCE:
        return None

    return {
        "memory": memory.replace("—", ""),
        "importance": max(1, min(3, importance)),
    }


async def extract_memory(message):
    global groq_client
    if groq_client is None:
        groq_client = Groq(api_key=GROQ_API_KEY)

    user_message = f"{message.author.name}: {clean_content(message)}"
    response = groq_client.chat.completions.create(
        model=MEMORY_EXTRACT_MODEL,
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
        stream=False,
        include_reasoning=False,
    )

    content = response.choices[0].message.content.strip()
    print(f"[EXTRACTED MEMORY]: {content}")
    print(f"[EXTRACTION TOKENS]: {response.usage.total_tokens}")
    return _parse_extraction(content)
