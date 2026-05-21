import os
from dotenv import load_dotenv
import discord
import requests

load_dotenv()


TOKEN = os.getenv("BOT_TOKEN")
MODEL = "sam860/lfm2.5:1.2b"

intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)

SYSTEM_PROMPT = """
You are a concise and helpful Discord assistant.
Keep responses natural and not overly verbose.
"""

async def get_memory(channel):
    messages = [message async for message in channel.history(limit=10)]
    messages.pop(0) # Remove most recent message (the one that triggered the response)
    messages.reverse()
    return "\n".join([f"{message.author.name}: {clean_message(message.content)}" for message in messages])

def clean_message(message):
    content = message.content

    for user in message.mentions:
        content = content.replace(f"<@{user.id}>", f"@{user.name}")
        content = content.replace(f"<@!{user.id}>", f"@{user.name}")

    return content

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")

@client.event
async def on_message(message):
    if message.author == client.user:
        return

    if not client.user in message.mentions:
        return

    context = await get_memory(message.channel)
    prompt = message.content[3:].strip()

    print(f"context: {context}\nprompt: {prompt}")

    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": MODEL,
            "prompt": f"{SYSTEM_PROMPT}\n\nContext: {context}\n\nUser: {prompt}\nAssistant:",
            "stream": False
        },
        timeout=120
    )

    result = response.json()["response"]

    if len(result) > 1900:
        result = result[:1900]

    await message.channel.send(result)

client.run(TOKEN)
