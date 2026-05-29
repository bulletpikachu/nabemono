import requests
from src.memory import MemoryManager
from src.prompts import clean_content, load_intent_classifier, load_affection_classifier, load_reminder_classifier
from src.config import INTENT_MODEL, AFFECTION_MODEL, REMINDER_MODEL, GROQ_API_KEY
from groq import Groq

groq_client = Groq(api_key=GROQ_API_KEY)

async def ollama_intent_classifier(message, memory: MemoryManager = None):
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

async def intent_classifier(message, memory: MemoryManager = None): 
    context = memory.get_messages(message.channel.id, 5, True) if memory else []
    chat_history = "\n".join(
        [f"{message.author.name}: {clean_content(message)}" for message in context]
    )
    prompt = (load_intent_classifier()
              .replace("{chat_history}", chat_history)
              .replace("{message}", f"{message.author.name}: {clean_content(message)}"))
    
    response = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": prompt},
        ],
        model=INTENT_MODEL,
        temperature=0.2,
        max_completion_tokens=1024,
    )

    intent = response.choices[0].message.content.strip()
    print(f"[INTENT]: {intent}")
    return intent

async def reminder_classifier(message):
    prompt = load_reminder_classifier()

    response = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": message},
        ],
        model=REMINDER_MODEL,
        temperature=0.2,
        max_completion_tokens=1024,
    )

    seconds = response.choices[0].message.content.strip()
    print(f"[REMINDER]: {seconds} seconds")
    return seconds


async def ollama_affection_classifier(message):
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

async def affection_classifier(message):
    prompt = load_affection_classifier().replace("{message}", message.content)
    response = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": prompt},
        ],
        model=AFFECTION_MODEL,
        temperature=0.2,
        max_completion_tokens=1024,
    )

    affection = response.choices[0].message.content.strip()
    print(f"[AFFECTION]: {affection}")
    return affection