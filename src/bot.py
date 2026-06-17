import discord
from discord.ext import commands
from discord import app_commands
from src.config import (
    CHANNEL_ID,
    MEMORY_DB_PATH,
    MEMORY_EMBEDDING_MODEL,
    MEMORY_MIN_SCORE,
    MEMORY_TOP_K,
    TOKEN,
)
from src.memory import MemoryManager, StoredMessage
from src.prompts import build_prompt, clean_content
from src.quotes import get_clear_quote
from src.classifier import intent_classifier, affection_classifier
from src.response import get_response, read_image
from src.affection import affection_check, get_affection, set_affection, update_affection, affection_ranking
from src.long_term_memory import LongTermMemory
from src.memory_extractor import extract_memory
import asyncio

intents = discord.Intents.default()
intents.message_content = True

client = commands.Bot(
    command_prefix="!",
    intents=intents)

response_memory = MemoryManager(max_messages=10)
intent_memory = MemoryManager(max_messages=10)
long_term_memory = LongTermMemory(
    db_path=MEMORY_DB_PATH,
    embedding_model=MEMORY_EMBEDDING_MODEL,
    top_k=MEMORY_TOP_K,
    min_score=MEMORY_MIN_SCORE,
)
OWNER_ID = 373690298855063553


def is_owner(user):
    return user.id == OWNER_ID

async def reminder_task(channel, user, seconds, reminder_text = "Test"):
    await asyncio.sleep(seconds)

    await channel.send(
        f"<@{user.id}> {reminder_text}"
    )

@client.event
async def on_ready():
    try:
        synced = await client.tree.sync()
        print(f"Synced {len(synced)} commands")
    except Exception as e:
        print(e)
    
    game_assets = {
        #"large_image": "https://bulletmaji.me/images/electiontally.png",
        "large_text": "im nabemono"
    }
    game = discord.Game("test", platform="test", assets=game_assets)
    await client.change_presence(status=discord.Status.online, activity=game)

    print(f"Logged in as {client.user}")


@client.tree.command(name="clear", description="clears nabemono's short term memory.")
async def clear(interaction: discord.Interaction):
    if not is_owner(interaction.user):
        await interaction.response.send_message("i don't want to forget!!")
        return
    response_memory.clear()
    intent_memory.clear()
    await interaction.response.send_message(get_clear_quote())


@client.tree.command(name="secret", description="secret!")
async def secret(interaction: discord.Interaction, code: str):
    if not is_owner(interaction.user):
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
    if not is_owner(interaction.user):
        await interaction.response.send_message("uhh.. who are you?")
        return
    set_affection(username, value)
    await interaction.response.send_message(f"set {username}'s affection to {value}", ephemeral=True)


@client.tree.command(name="memory_search", description="search nabemono's long term memory")
async def memory_search(interaction: discord.Interaction, query: str):
    if not is_owner(interaction.user):
        await interaction.response.send_message("uhh.. who are you?", ephemeral=True)
        return

    await interaction.response.defer(ephemeral=True, thinking=True)
    memories = long_term_memory.search(query, min_score=0)
    if not memories:
        await interaction.followup.send("no memories found", ephemeral=True)
        return

    lines = [
        f"{memory.id}. [{memory.score:.2f}] {memory.username}: {memory.content}"
        for memory in memories
    ]
    await interaction.followup.send("\n".join(lines)[:1900], ephemeral=True)


@client.tree.command(name="memory_forget", description="delete one long term memory")
async def memory_forget(interaction: discord.Interaction, memory_id: int):
    if not is_owner(interaction.user):
        await interaction.response.send_message("uhh.. who are you?", ephemeral=True)
        return

    deleted = long_term_memory.forget(memory_id)
    if deleted:
        await interaction.response.send_message(f"forgot memory {memory_id}", ephemeral=True)
    else:
        await interaction.response.send_message(f"couldn't find memory {memory_id}", ephemeral=True)


@client.tree.command(name="memory_clear_user", description="clear long term memories for a user")
async def memory_clear_user(interaction: discord.Interaction, username: str):
    if not is_owner(interaction.user):
        await interaction.response.send_message("uhh.. who are you?", ephemeral=True)
        return

    deleted = long_term_memory.clear_user(username)
    await interaction.response.send_message(
        f"forgot {deleted} memories for {username}",
        ephemeral=True,
    )


@client.event
async def on_message(message):
    # -------- READ IMAGES --------
    # Read any images sent to CHANNEL_ID and append description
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

    # -------- MESSAGE CHECKS --------
    # Deterministic checks for messages. Usually ignored, but can trigger specific responses.
    
    if message.author.bot: # ignore any bot messages
        return
    
    if message.content.startswith("!"): # ignore commands meant for other bots
        print("[INTENT]: !")
        return
    if message.content.startswith("l!"): # lobtris commands
        print("[INTENT]: l!")
        return

    if client.user not in message.mentions:
        if message.channel.id != CHANNEL_ID:
            return

    if message.content.lower().startswith("yo betanine"):
        sticker = discord.utils.get(message.guild.stickers, id=1485928821038383314)
        await message.channel.send(stickers=[sticker])
        return

    # -------- MEMORY RETRIEVAL --------
    try:
        memory_query = {clean_content(message)}
        long_term_memories = long_term_memory.search(
            memory_query,
            user_id=message.author.id,
            channel_id=message.channel.id,
            min_score=0.5,
        )
        print(
            "[MEMORY RETRIEVED]: "
            + ", ".join([f"{memory.id}:{memory.score:.2f}" for memory in long_term_memories])
        )
    except Exception as e:
        print(f"[MEMORY SEARCH ERROR]: {e}")
        long_term_memories = []

    # -------- BUILD PROMPT --------
    affection_state = affection_check(get_affection(message.author.name))
    prompt = await build_prompt(
        message,
        affection_state,
        response_memory,
        long_term_memories=long_term_memories,
    )

    # -------- SEND RESPONSE --------
    async with message.channel.typing():
        sentences = await get_response(prompt)
        for sentence in sentences:
            if not sentence:
                continue
            if len(sentence) <= 1900:
                await message.channel.send(sentence)
            else:
                for start in range(0, len(sentence), 1900):
                    await message.channel.send(sentence[start : start + 1900])

    affection = await affection_classifier(message)
    update_affection(message.author.name, affection)

    # -------- MEMORY EXTRACTION --------
    try:
        extracted_memory = await extract_memory(message)
        if extracted_memory:
            memory_id = long_term_memory.remember(
                user_id=message.author.id,
                username=message.author.name,
                channel_id=message.channel.id,
                content=extracted_memory["memory"],
                source_message_id=message.id,
                importance=extracted_memory["importance"],
            )
            print(f"[MEMORY STORED]: {memory_id} {extracted_memory['memory']}")
    except Exception as e:
        print(f"[MEMORY ERROR]: {e}")


def run_bot():
    client.run(TOKEN)
