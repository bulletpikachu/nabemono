import requests
from src.memory import MemoryManager
from src.prompts import clean_content, load_intent_classifier, load_affection_classifier
from src.config import INTENT_MODEL, AFFECTION_MODEL


async def intent_classifier(message, memory: MemoryManager = None):
    context = memory.get_messages(message.channel.id, 5, True) if memory else []
    chat_history = "\n".join(
        [f"{message.author.name}: {clean_content(message)}" for message in context]
    )
    prompt = (load_intent_classifier()
              .replace("{chat_history}", chat_history)
              .replace("{message}", f"{message.author.name}: {clean_content(message)}"))

    response = requests.post(
        "http://0.0.0.0:11434/api/generate",
        json={
            "model": INTENT_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "stop": ["\n", " "],
            },
        },
        timeout=120,
    )

    response.raise_for_status()
    result = response.json()
    intent = result.get("response", "").strip()
    print(f"[INTENT]: {intent}")
    return intent


async def affection_classifier(message):
    prompt = load_affection_classifier().replace("{message}", message.content)

    response = requests.post(
        "http://0.0.0.0:11434/api/generate",
        json={
            "model": AFFECTION_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "stop": ["\n", " "],
            },
        },
        timeout=120,
    )

    response.raise_for_status()
    result = response.json()
    affection = result.get("response", "").strip()
    print(f"[AFFECTION]: {affection}")
    return affection
