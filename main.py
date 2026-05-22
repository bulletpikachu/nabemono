import os
from dotenv import load_dotenv
import discord
import requests

load_dotenv()


TOKEN = os.getenv("BOT_TOKEN")
MODEL = "sam860/lfm2.5:1.2b"

with open("system_prompt.txt", "r") as f:
    SYSTEM_PROMPT = f.read()

intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)

async def get_memory(channel):
    messages = [message async for message in channel.history(limit=10)]
    messages.pop(0) # Remove most recent message (the one that triggered the response)
    messages.reverse()
    return "\n".join([f"{message.author.name}: {clean_content(message)}" for message in messages])

def clean_content(message):
    content = message.content

    for user in message.mentions:
        replacement = ""

        if user.id != client.user.id:
            replacement = f"@{user.name}"

        content = content.replace(f"<@{user.id}>", replacement)
        content = content.replace(f"<@!{user.id}>", replacement)

    return content

async def prompt_builder(message):
    context = await get_memory(message.channel)
    prompt = clean_content(message)

    print(f"{SYSTEM_PROMPT}\n\nRECENT CHAT: {context}\n\nUSER PROMPT: {prompt}\n\nRESPONSE:")

    return f"{SYSTEM_PROMPT}\n\nRECENT CHAT: {context}\n\nUSER PROMPT: {prompt}\n\nRESPONSE:"

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")

@client.event
async def on_message(message):
    if message.author == client.user:
        return

    if not client.user in message.mentions:
        return

    prompt = await prompt_builder(message)

    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    result = response.json()["response"]

    if len(result) > 1900:
        result = result[:1900]

    await message.channel.send(result)

client.run(TOKEN)
