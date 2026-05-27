import os
import re
from dotenv import load_dotenv
import discord
import requests
import json
import asyncio
import aiohttp
from pathlib import Path
from groq import Groq

load_dotenv()


TOKEN = os.getenv("BOT_TOKEN")
INTENT_MODEL = os.getenv("INTENT_MODEL")
RESPONSE_MODEL = os.getenv("RESPONSE_MODEL")
AFFECTION_MODEL = os.getenv("AFFECTION_MODEL")
groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
)

intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)

def load_system_prompt():
    return Path("prompts/system_prompt.txt").read_text(encoding="utf-8")

def load_intent_classifier():
    return Path("prompts/classifier.txt").read_text(encoding="utf-8")

def load_intent(intent):
    return Path(f"prompts/intents/{intent}.txt").read_text(encoding="utf-8")

def load_affection_classifier():
    return Path("prompts/affection.txt").read_text(encoding="utf-8")

def load_affection(affection):
    return Path(f"prompts/affections/{affection}.txt").read_text(encoding="utf-8")

async def get_memory(channel, limit=10, exclude_self=True):
    messages = [message async for message in channel.history(limit=limit)]
    messages.reverse()
    if exclude_self:
        messages.pop() # remove the message that triggered the response
    # print("\n".join([f"[{message.created_at}] {message.author.name}: {clean_content(message)}" for message in messages]))
    return messages

def clean_content(message):
    content = message.content

    for user in message.mentions:
        content = content.replace(f"<@{user.id}>", f"@{user.name}")
        content = content.replace(f"<@!{user.id}>", f"@{user.name}")

    return content

async def prompt_builder(message, intent, affection="neutral"):
    system_prompt = load_system_prompt()
    context = await get_memory(message.channel, 10, True)
    chat_history = "\n".join([f"{message.author.name}: {clean_content(message)}" for message in context])

    prompt = (system_prompt
             .replace("{chat_history}", chat_history)
             .replace("{intent}", load_intent(intent))
             .replace("{message}", f"{message.author.name}: {clean_content(message)}")
             .replace("{affection}", load_affection(affection)
                      .replace("{user}", message.author.name)))
    print(prompt)
    
    return prompt

def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+|\n+', text.strip())

def get_response(prompt):
    stream = groq_client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": prompt,
            }
        ],
        model=RESPONSE_MODEL,
        temperature=0.6,
        max_completion_tokens=1024,
        stream=True,
        include_reasoning=False,
    )

    buffer = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            buffer += chunk.choices[0].delta.content
            
            # Check for completed sentence
            sentences = re.split(r'(?<=[.!?])\s+|\n+', buffer)
            
            # Yield all complete sentences except the last one (which might be incomplete)
            for sentence in sentences[:-1]:
                if sentence.strip():
                    if sentence.rstrip().endswith(".."):
                        yield sentence.strip()
                    else:
                        yield sentence.strip().rstrip(".")
            
            # Keep the incomplete part in the buffer
            buffer = sentences[-1]
    
    # Yield any remaining text
    if buffer.strip():
        yield buffer.strip().rstrip(".")
    

async def intent_classifier(message):
    context = await get_memory(message.channel, 10, False)
    chat_history = "\n".join([f"{message.author.name}: {clean_content(message)}" for message in context])
    prompt = (load_intent_classifier()
              .replace("{message}", chat_history))
    
    response = requests.post(
        "http://0.0.0.0:11434/api/generate",
        json={
            "model": INTENT_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "stop": ["\n", " "]
            }
        },
        timeout=120,
    )

    response.raise_for_status()
    result = response.json()
    intent = result.get("response", "").strip()
    print(f"[INTENT]: {intent}")
    return intent

async def affection_classifier(message):
    context = message.content
    prompt = (load_affection_classifier()
              .replace("{message}", context))

    response = requests.post(
        "http://0.0.0.0:11434/api/generate",
        json={
            "model": AFFECTION_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.3,
                "stop": ["\n", " "]
            }
        },
        timeout=120,
    )

    response.raise_for_status()
    result = response.json()
    affection = result.get("response", "").strip()
    print(f"[AFFECTION]: {affection}")
    return affection

def affection_formula(delta, affection):
    print(f"Calculating affection change: delta={delta}, current_affection={affection}")
    adjusted_delta = float(delta) * (1 - float(affection)/100)**2
    print(f"Adjusted affection change: {adjusted_delta}")
    return (float(delta) * (1 - float(affection)/100)**2)

def update_affection(user, delta):
    affection_file = Path("affection.csv")
    affection_file.touch(exist_ok=True)

    lines = affection_file.read_text(encoding="utf-8").splitlines()
    updated_lines = []
    found = False

    for line in lines:
        if not line.strip():
            continue

        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) < 3:
            updated_lines.append(line)
            continue

        name, value, counter = parts
        if name == user:
            found = True
            try:
                value_num = float(value)
            except ValueError:
                value_num = 50
            try:
                counter_num = int(counter)
            except ValueError:
                counter_num = 0

            value_num += affection_formula(delta, value_num)
            counter_num += 1
            updated_lines.append(f"{name},{value_num},{counter_num}")
        else:
            updated_lines.append(line)

    if not found:
        updated_lines.append(f"{user},50,0")

    affection_file.write_text("\n".join(updated_lines) + ("\n" if updated_lines else ""), encoding="utf-8")

def get_affection(user):
    affection_file = Path("affection.csv")
    affection_file.touch(exist_ok=True)

    lines = affection_file.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue

        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) < 3:
            continue

        name, value, counter = parts
        if name == user:
            try:
                return float(value)
            except ValueError:
                return 50.0

    return 50.0

def affection_check(affection):
    affection_state = "hate"

    if (affection) > 20.0:
        affection_state = "slight_hate"
    if (affection) > 30.0:
        affection_state = "dislike"
    if (affection) > 40.0:
        affection_state = "slight_dislike"
    if (affection) > 50.0:
        affection_state = "slight_like"
    if (affection) > 60.0:
        affection_state = "like"
    if (affection) > 70.0:
        affection_state = "slight_love"
    if (affection) > 90.0:
        affection_state = "love"

    return affection_state

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")

@client.event
async def on_message(message):
    if message.author.bot:
        return
    
    intent = "neutral" # default intent
    if client.user not in message.mentions:
        if message.channel.id != int(os.getenv("CHANNEL_ID")):
            return
        intent = await intent_classifier(message)
        if intent.lower() == "ignore":
            return

    affection_state = affection_check(get_affection(message.author.name))

    prompt = await prompt_builder(message, intent, affection_state)

    async with message.channel.typing():
        for sentence in get_response(prompt):
            if len(sentence) > 1900:
                sentence = sentence[:1900]
            await message.channel.send(sentence)
    
    # TO-DO: affection classifier
    affection = await affection_classifier(message)
    update_affection(message.author.name, affection)

client.run(TOKEN)
