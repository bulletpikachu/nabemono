from __future__ import annotations

import json

import discord

from src.music.context import guild_from_message, voice_channel_from_user
from src.music.player import MusicManager, music_manager
from src.music.service import enqueue_youtube


async def music_queue(
    original_message: discord.Message,
    manager: MusicManager = music_manager,
) -> str:
    guild = guild_from_message(original_message)
    session = manager.get(guild.id)
    snapshot = (
        session.snapshot()
        if session is not None
        else {"status": "empty", "current": None, "queue": []}
    )
    return json.dumps(
        {"guild_id": guild.id, **snapshot},
        ensure_ascii=False,
    )


async def music_play(
    original_message: discord.Message,
    url: str,
    manager: MusicManager = music_manager,
) -> str:
    guild = guild_from_message(original_message)
    voice_channel = voice_channel_from_user(original_message.author)
    selection, result = await enqueue_youtube(
        manager,
        guild,
        voice_channel,
        original_message.channel,
        url,
    )
    session = manager.get(guild.id)

    return json.dumps(
        {
            "status": "playing" if result.started else "queued",
            "tracks_added": result.count,
            "queue_position": result.position,
            "playlist_title": selection.playlist_title,
            "playlist_truncated": selection.truncated,
            "queue": session.snapshot() if session is not None else None,
        },
        ensure_ascii=False,
    )
