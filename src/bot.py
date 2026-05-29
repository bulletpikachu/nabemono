import discord
from discord.ext import commands
from discord import app_commands
from src.config import CHANNEL_ID, TOKEN
from src.memory import MemoryManager, StoredMessage
from src.prompts import build_prompt
from src.quotes import get_clear_quote
from src.classifier import intent_classifier, affection_classifier, reminder_classifier
from src.response import get_response, read_image
from src.affection import affection_check, get_affection, set_affection, update_affection, affection_ranking
import asyncio

intents = discord.Intents.default()
intents.message_content = True

client = commands.Bot(
    command_prefix="!",
    intents=intents)

response_memory = MemoryManager(max_messages=10)
intent_memory = MemoryManager(max_messages=10)

async def reminder_task(channel, user, seconds, reminder_text = "Test"):
    await asyncio.sleep(seconds)

    await channel.send(
        f"<@{user.id}> {reminder_text}"
    )

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")

    try:
        synced = await client.tree.sync()
        print(f"Synced {len(synced)} commands")
    except Exception as e:
        print(e)


@client.tree.command(name="clear", description="clears nabemono's short term memory.")
async def clear(interaction: discord.Interaction):
    if interaction.user.id != 373690298855063553:
        await interaction.response.send_message("i don't want to forget!!")
        return
    response_memory.clear()
    intent_memory.clear()
    await interaction.response.send_message(get_clear_quote())


@client.tree.command(name="secret", description="secret!")
async def secret(interaction: discord.Interaction, code: str):
    if interaction.user.id != 373690298855063553:
        await interaction.response.send_message("you found the secret command!", ephemeral=True)
        return
    await interaction.channel.send(code)
    await interaction.response.send_message("sent", ephemeral=True)


@client.tree.command(name="affection", description="view affection leaderboard")
async def affection(interaction: discord.Interaction):
    ranking = affection_ranking()
    lines = []

    for i, (username, value) in enumerate(ranking):
        lines.append(f"{i+1}. {username:<20} {value:>0.0f}")

    text = "```\n" + "          \n".join(lines) + "\n```"

    embed = discord.Embed(
        title="♡♡♡ HEART METER ♡♡♡",
        description=text,
        color=discord.Color.pink(),
        timestamp=discord.utils.utcnow()
    )
    embed.set_footer(text="\"hmpf\"", icon_url="https://bulletmaji.me/images/electiontally.png")
    embed.set_author(name="nabemono's lovey dovey")

    await interaction.response.send_message(embed=embed)
    return

@client.tree.command(name="setaffection", description="set someone's affection")
async def setaffection(interaction: discord.Interaction, username: str, value: float):
    if interaction.user.id != 373690298855063553:
        await interaction.response.send_message("uhh.. who are you?")
        return
    set_affection(username, value)
    await interaction.response.send_message(f"set {username}'s affection to {value}", ephemeral=True)


@client.event
async def on_message(message):
    if (
    message.channel.id == CHANNEL_ID
    and message.attachments
    and message.attachments[0].content_type
    and message.attachments[0].content_type.startswith("image/")
    ):
        url = message.attachments[0].url
        print(url)
        message.content += (f"\nATTACHED IMAGE: {read_image(url)}")

    response_memory.add_message(message)
    intent_memory.add_message(StoredMessage(message))
    

    if message.embeds:
        if message.author == client.user:
            response_memory.pop(message.channel.id) # might cause a bug since the only embed is now a command. maybe doesn't count as a message?
            intent_memory.pop(message.channel.id)

    if message.author.bot:
        return

    if message.channel.id != CHANNEL_ID:
        return
    
    if message.content.startswith("!"): # ignore commands meant for other bots
        print("[INTENT]: !")
        return
    if message.content.startswith("l!"): # lobtris commands
        print("[INTENT]: l!")
        return

    if message.content == "yo betanine":
        sticker = discord.utils.get(message.guild.stickers, id=1485928821038383314)
        await message.channel.send(stickers=[sticker])
        return
    
    if client.user not in message.mentions:
        intent = "ignore" # default to ignore if not pinged

    classified_intent = await intent_classifier(message, intent_memory)
    if classified_intent.lower() != "ignore":
        intent = classified_intent.lower()
    
    if intent == "function_reminder":
        seconds = int(await reminder_classifier(message.content))
        asyncio.create_task(
            reminder_task(
                message.channel,
                message.author,
                seconds,
                "REMINDER!!!!!!"
            )
        )

    if intent == "ignore":
        return

    affection_state = affection_check(get_affection(message.author.name))
    prompt = await build_prompt(message, affection_state, response_memory)

    async with message.channel.typing():
        for sentence in get_response(prompt):
            if len(sentence) > 1900:
                sentence = sentence[:1900]
            await message.channel.send(sentence)

    affection = await affection_classifier(message)
    update_affection(message.author.name, affection)


def run_bot():
    client.run(TOKEN)
