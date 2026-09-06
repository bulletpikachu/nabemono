from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

import discord

from src.music.models import (
    EnqueueResult,
    Track,
    format_duration,
    format_track_label,
    remaining_queue_seconds,
)
from src.music.telemetry import music_telemetry
from src.music.youtube import build_ffmpeg_before_options, resolve_youtube_audio

logger = logging.getLogger(__name__)


def _track_payload(track: Track) -> dict[str, Any]:
    return {
        "title": track.title,
        "url": track.url,
        "duration_seconds": track.duration,
    }


def _format_track_link(track: Track, elapsed: float | None = None) -> str:
    label = discord.utils.escape_markdown(format_track_label(track, elapsed=elapsed))
    return f"[{label}](<{track.url}>)"


class MusicSession:
    def __init__(
        self,
        guild: discord.Guild,
        on_close: Callable[[], None],
    ) -> None:
        self.guild = guild
        self.on_close = on_close
        self.queue: deque[Track] = deque()
        self.current: Track | None = None
        self.voice_client: discord.VoiceClient | None = None
        self.text_channel: discord.abc.Messageable | None = None
        self.connect_lock = asyncio.Lock()
        self.closed = False
        self.playback_started_at: float | None = None
        self.pause_started_at: float | None = None
        self.paused_duration = 0.0

    def _reset_playback_clock(self) -> None:
        self.playback_started_at = None
        self.pause_started_at = None
        self.paused_duration = 0.0

    def elapsed_seconds(self) -> float | None:
        if self.playback_started_at is None:
            return None

        now = time.monotonic()
        paused = self.paused_duration
        if self.pause_started_at is not None:
            paused += now - self.pause_started_at
        return max(0.0, now - self.playback_started_at - paused)

    async def connect(
        self,
        channel: discord.VoiceChannel | discord.StageChannel,
        *,
        move: bool = False,
    ) -> str:
        if self.closed:
            raise RuntimeError("This music session has already ended.")

        async with self.connect_lock:
            existing = self.guild.voice_client
            if existing is not None and existing.is_connected():
                if existing.channel.id == channel.id:
                    self.voice_client = existing
                    return "already_here"
                if not move:
                    raise RuntimeError(
                        "The bot is already playing in another voice channel."
                    )
                try:
                    await existing.move_to(channel, timeout=20)
                except (asyncio.TimeoutError, discord.DiscordException) as error:
                    raise RuntimeError(
                        "Could not connect to that voice channel."
                    ) from error
                self.voice_client = existing
                return "moved"

            try:
                self.voice_client = await channel.connect(
                    timeout=20,
                    reconnect=True,
                    self_deaf=True,
                )
            except (asyncio.TimeoutError, discord.DiscordException) as error:
                raise RuntimeError(
                    "Could not connect to that voice channel."
                ) from error
            return "joined"

    def enqueue(
        self,
        tracks: Sequence[Track],
        text_channel: discord.abc.Messageable,
        requester: object | None = None,
    ) -> EnqueueResult:
        if self.closed:
            raise RuntimeError("This music session has already ended.")
        if not tracks:
            raise RuntimeError("No tracks to enqueue.")

        self.text_channel = text_channel
        track_list = list(tracks)
        user_id = getattr(requester, "id", None)
        username = getattr(requester, "display_name", None) or getattr(
            requester, "name", None
        )
        for track in track_list:
            if user_id is not None:
                track.requested_by_id = int(user_id)
            if username is not None:
                track.requested_by_name = str(username)
            music_telemetry.record(
                "requested",
                guild_id=self.guild.id,
                track=track,
            )

        if self.current is None:
            self.current = track_list[0]
            self.queue.extend(track_list[1:])
            asyncio.create_task(self._start_track(track_list[0]))
            return EnqueueResult(started=True, count=len(track_list), position=0)

        self.queue.extend(track_list)
        return EnqueueResult(
            started=False,
            count=len(track_list),
            position=len(self.queue) - len(track_list) + 1,
        )

    async def _start_track(self, track: Track) -> None:
        try:
            stream_url, title, http_headers, audio_codec, duration = (
                await asyncio.to_thread(resolve_youtube_audio, track.url)
            )
            if self.closed or self.current is not track:
                return

            track.title = title
            if duration is not None:
                track.duration = duration
            ffmpeg_options = (
                {"codec": "copy"}
                if audio_codec == "opus"
                else {"bitrate": 192}
            )
            source = discord.FFmpegOpusAudio(
                stream_url,
                before_options=build_ffmpeg_before_options(http_headers),
                options="-vn",
                **ffmpeg_options,
            )

            if self.voice_client is None or not self.voice_client.is_connected():
                source.cleanup()
                raise RuntimeError("The bot is no longer connected to voice.")

            loop = asyncio.get_running_loop()

            def after_playback(error: Exception | None) -> None:
                loop.call_soon_threadsafe(
                    asyncio.create_task,
                    self._finish_track(track, error),
                )

            self._reset_playback_clock()
            self.playback_started_at = time.monotonic()
            self.voice_client.play(source, after=after_playback)
            music_telemetry.record(
                "played",
                guild_id=self.guild.id,
                track=track,
            )
            await self._send_notice(
                f"Now playing: **{discord.utils.escape_markdown(title)[:250]}**"
            )
        except Exception as error:
            logger.exception("Could not play %s", track.url)
            await self._send_notice(
                "Could not stream that YouTube URL. Skipping it."
            )
            await self._finish_track(track, error)

    async def _finish_track(
        self,
        track: Track,
        error: Exception | None,
    ) -> None:
        if self.closed or self.current is not track:
            return

        if error is not None:
            logger.error("Playback failed in guild %s: %s", self.guild.id, error)
            music_telemetry.record(
                "failed",
                guild_id=self.guild.id,
                track=track,
            )

        self.current = None
        self._reset_playback_clock()
        if self.queue:
            next_track = self.queue.popleft()
            self.current = next_track
            asyncio.create_task(self._start_track(next_track))

    async def skip(self) -> bool:
        if self.current is None:
            return False

        track = self.current
        music_telemetry.record(
            "skipped",
            guild_id=self.guild.id,
            track=track,
        )
        if self.voice_client is not None and (
            self.voice_client.is_playing() or self.voice_client.is_paused()
        ):
            self.voice_client.stop()

        await self._finish_track(track, None)
        return True

    def pause(self) -> str:
        voice_client = self.voice_client
        if voice_client is None or not voice_client.is_connected():
            return "not_playing"
        if voice_client.is_paused():
            return "already_paused"
        if not voice_client.is_playing():
            return "not_playing"

        voice_client.pause()
        self.pause_started_at = time.monotonic()
        return "paused"

    def resume(self) -> str:
        voice_client = self.voice_client
        if voice_client is None or not voice_client.is_paused():
            return "not_paused"

        voice_client.resume()
        if self.pause_started_at is not None:
            self.paused_duration += time.monotonic() - self.pause_started_at
            self.pause_started_at = None
        return "resumed"

    def remove_from_queue(self, number: int) -> Track | None:
        if number < 1 or number > len(self.queue):
            return None

        items = list(self.queue)
        removed = items.pop(number - 1)
        self.queue = deque(items)
        return removed

    def swap_queued(self, first: int, second: int) -> bool:
        count = len(self.queue)
        if not (1 <= first <= count and 1 <= second <= count):
            return False
        if first == second:
            return True

        items = list(self.queue)
        items[first - 1], items[second - 1] = items[second - 1], items[first - 1]
        self.queue = deque(items)
        return True

    def snapshot(self) -> dict[str, Any]:
        current = None
        if self.current is not None:
            current = {
                **_track_payload(self.current),
                "elapsed_seconds": self.elapsed_seconds(),
                "paused": self.pause_started_at is not None,
            }

        remaining_seconds, remaining_complete = remaining_queue_seconds(
            self.current,
            self.queue,
            elapsed=self.elapsed_seconds(),
        )

        return {
            "status": (
                "empty"
                if current is None and not self.queue
                else "paused"
                if current is not None and current["paused"]
                else "playing"
            ),
            "current": current,
            "queue": [
                {"position": position, **_track_payload(track)}
                for position, track in enumerate(self.queue, start=1)
            ],
            "remaining_seconds": remaining_seconds,
            "remaining_complete": remaining_complete,
        }

    def describe_queue(self) -> str:
        if self.current is None and not self.queue:
            return "The queue is empty."

        lines: list[str] = []
        if self.current is not None:
            elapsed = self.elapsed_seconds()
            display_elapsed = 0.0 if elapsed is None else elapsed
            line = (
                "Now playing: "
                f"{_format_track_link(self.current, elapsed=display_elapsed)}"
            )
            if self.pause_started_at is not None:
                line += " (paused)"
            lines.append(line)

        if self.queue:
            lines.extend(
                [
                    "",
                    "Up next:",
                    *[
                        f"{index}. {_format_track_link(track)}"
                        for index, track in enumerate(self.queue, start=1)
                    ],
                ]
            )

        remaining_seconds, remaining_complete = remaining_queue_seconds(
            self.current,
            self.queue,
            elapsed=self.elapsed_seconds(),
        )
        remaining_label = format_duration(remaining_seconds) or "0:00"
        if lines:
            lines.append("")
        if remaining_complete:
            lines.append(f"Queue length: {remaining_label}")
        else:
            lines.append(f"Queue length: {remaining_label}+ (some durations unknown)")

        output = "\n".join(lines)
        return output if len(output) <= 1_900 else f"{output[:1_897]}..."

    async def _send_notice(self, message: str) -> None:
        if self.text_channel is None:
            return
        try:
            await self.text_channel.send(
                message,
                allowed_mentions=discord.AllowedMentions.none(),
            )
        except discord.DiscordException:
            pass

    async def close(self) -> None:
        if self.closed:
            return

        self.closed = True
        self.queue.clear()
        self.current = None
        self._reset_playback_clock()
        self.on_close()

        if self.voice_client is not None:
            if self.voice_client.is_playing() or self.voice_client.is_paused():
                self.voice_client.stop()
            if self.voice_client.is_connected():
                await self.voice_client.disconnect(force=True)


class MusicManager:
    def __init__(self) -> None:
        self.sessions: dict[int, MusicSession] = {}

    def get(self, guild_id: int) -> MusicSession | None:
        return self.sessions.get(guild_id)

    def get_or_create(self, guild: discord.Guild) -> MusicSession:
        session = self.sessions.get(guild.id)
        if session is None:
            guild_id = guild.id
            session = MusicSession(
                guild,
                lambda: self.sessions.pop(guild_id, None),
            )
            self.sessions[guild_id] = session
        return session


music_manager = MusicManager()
