import discord
from discord.ext import commands
from discord import app_commands
from src.config import CHANNEL_ID, TOKEN
from src.memory import MemoryManager, StoredMessage
from src.prompts import build_prompt
from src.classifier import intent_classifier, affection_classifier
from src.response import get_response
from src.affection import affection_check, get_affection, update_affection, affection_ranking

intents = discord.Intents.default()
intents.message_content = True

client = commands.Bot(
    command_prefix="!",
    intents=intents)

response_memory = MemoryManager(max_messages=10)
intent_memory = MemoryManager(max_messages=10)
    
async def send_affection_leaderboard(message):
    async with message.channel.typing():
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
        await message.channel.send(embed=embed)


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
        await interaction.response.send_message("i don't want to forget!")
        return
    response_memory.clear()
    intent_memory.clear()
    await interaction.response.send_message("ow! ...what happened?")


@client.tree.command(name="secret", description="secret!")
async def secret(interaction: discord.Interaction, code: str):
    if interaction.user.id != 373690298855063553:
        await interaction.response.send_message("you found the secret command!", ephemeral=True)
        return
    await interaction.channel.send(code)
    await interaction.response.send_message("sent", ephemeral=True)

@client.event
async def on_message(message):
    response_memory.add_message(message)
    intent_memory.add_message(StoredMessage(message))

    if message.embeds:
        if message.author == client.user:
            response_memory.edit_last_message_content(message.channel.id, "EMBED")
            intent_memory.edit_last_message_content(message.channel.id, "EMBED")

    if message.author.bot:
        return


    if client.user not in message.mentions: # Always respond if pinged

        if message.channel.id != CHANNEL_ID:
            return
        
        if message.content.startswith("!"): # ignore commands meant for other bots
            print("[INTENT]: !")
            return
        if message.content.startswith("l!"): # lobtris commands
            print("[INTENT]: l!")
            return
    
        
        if message.content == "yo betanine":
            await message.channel.send("https://media.discordapp.net/stickers/1485928821038383314.webp?size=320&quality=lossless")
            return

        intent = await intent_classifier(message, intent_memory)
        if intent.lower() == "ignore":
            return
        if intent.lower() == "affection_status":
            intent_memory.edit_last_message_content(message.channel.id, "")
            await send_affection_leaderboard(message)
            return

    else:
        print("[INTENT]: pinged")
        intent = await intent_classifier(message, intent_memory)
        if intent.lower() == "affection_status":
            intent_memory.edit_last_message_content(message.channel.id, "")
            await send_affection_leaderboard(message)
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
