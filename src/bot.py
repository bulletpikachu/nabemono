import discord
from discord.ext import commands
from discord import app_commands
from src.config import (
    CHANNEL_IDS,
    MESSAGE_INDEX_AUTO_BACKFILL,
    MESSAGE_INDEX_BACKFILL_LIMIT,
    NATIVE_IMAGE_LIMIT,
    NATIVE_IMAGE_TOTAL_MAX_BYTES,
    OLD_TOOL_RESULT_MAX_CHARS,
    OWNER_ID,
    PERSONA_DASHBOARD_PASSWORD,
    RESPONSE_HISTORY_HIGH_WATERMARK,
    RESPONSE_HISTORY_MAX_CHARS,
    RESPONSE_HISTORY_MESSAGES,
    TOKEN,
    WEB_BASE_URL,
    WEB_HOST,
    WEB_PORT,
)
from src.short_term_memory import MemoryManager
from src.message_index import message_index
from src.quotes import get_clear_quote
from src.classifier import affection_classifier
from src.response import get_response
from src.autonomy import AutonomyManager
from src.reactions import ReactionManager
from src.turns import TurnCoordinator
from src.affection import affection_check, get_affection, set_affection, update_affection, affection_ranking
from src.analytics import AutonomyAnalyticsStore, ResponseAnalytics, ResponseAnalyticsStore
from src.web import WebServer
from src.persona.service import persona_store
from src.reminders import reminder_scheduler
from src.canvas.commands import register_canvas_commands
from src.canvas.scheduler import canvas_scheduler
from src.iou.commands import register_iou_commands
import asyncio
import json
from datetime import datetime, timezone

intents = discord.Intents.default()
intents.message_content = True


class NabemonoBot(commands.Bot):
    def __init__(self) -> None:
        super().__init__(command_prefix="!", intents=intents)
        self.web = WebServer(
            WEB_HOST,
            WEB_PORT,
            persona_store,
            PERSONA_DASHBOARD_PASSWORD,
            WEB_BASE_URL,
        )
        self._backfill_task: asyncio.Task | None = None

    async def setup_hook(self) -> None:
        await super().setup_hook()
        await self.web.start()

    async def close(self) -> None:
        if self._backfill_task and not self._backfill_task.done():
            self._backfill_task.cancel()
            try:
                await self._backfill_task
            except asyncio.CancelledError:
                pass
        from src.http_client import close_http_session

        await close_http_session()
        await turn_coordinator.close()
        await canvas_scheduler.close()
        await self.web.close()
        await super().close()


client = NabemonoBot()
register_canvas_commands(client)
register_iou_commands(client)

response_memory = MemoryManager(
    max_messages=max(RESPONSE_HISTORY_HIGH_WATERMARK, RESPONSE_HISTORY_MESSAGES),
    low_watermark=RESPONSE_HISTORY_MESSAGES,
    describe_images=True,
    old_tool_result_max_chars=OLD_TOOL_RESULT_MAX_CHARS,
    native_image_limit=NATIVE_IMAGE_LIMIT,
    native_image_total_max_bytes=NATIVE_IMAGE_TOTAL_MAX_BYTES,
    max_context_chars=RESPONSE_HISTORY_MAX_CHARS,
)
autonomy_analytics_store = AutonomyAnalyticsStore()
autonomy = AutonomyManager(
    response_memory,
    respond=lambda target, kind: turn_coordinator.submit_autonomous(target, kind),
    on_decision=autonomy_analytics_store.append,
)
reaction_manager = ReactionManager(response_memory)
turn_coordinator = TurnCoordinator(
    response_memory,
    respond=lambda turn: _reply_turn(turn),
    on_mention_started=autonomy.mention_reply_started,
    on_mention_finished=autonomy.mention_reply_finished,
)
analytics_store = ResponseAnalyticsStore()


def is_owner(user):
    return user.id == OWNER_ID


def _analytics_timestamp(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    return datetime.now(timezone.utc)


def _store_response_analytics(
    message_id,
    response_time,
    request_message,
    analytics_info,
    is_interim=False,
):
    request_time = request_message.created_at or datetime.now(timezone.utc)
    latency_ms = max(
        0,
        int((response_time - request_time).total_seconds() * 1000),
    )
    record = ResponseAnalytics(
        message_id=message_id,
        request_message_id=request_message.id,
        channel_id=request_message.channel.id,
        model=analytics_info["model"],
        timestamp=response_time,
        latency_ms=latency_ms,
        input_tokens=analytics_info["input_tokens"],
        cached_tokens=analytics_info.get("cached_tokens", 0),
        output_tokens=analytics_info["output_tokens"],
        thought_tokens=analytics_info["thought_tokens"],
        tool_tokens=analytics_info["tool_tokens"],
        total_tokens=analytics_info["total_tokens"],
        tool_steps=analytics_info["tool_steps"],
        thought_signatures=analytics_info["thought_signatures"],
        tool_results=analytics_info["tool_results"],
        is_interim=is_interim,
    )
    analytics_store.append(record)


_ENTRY_POINT_COMMAND_TYPE = 4
_ENTRY_POINT_BULK_UPDATE_ERROR_CODE = 50240


async def _sync_commands(bot_client=None):
    """Sync global slash commands, preserving any Discord Activity Entry Point command."""
    target = bot_client or client
    try:
        return await target.tree.sync()
    except discord.HTTPException as error:
        if error.code != _ENTRY_POINT_BULK_UPDATE_ERROR_CODE or target.application_id is None:
            raise
        existing = await target.http.get_global_commands(target.application_id)
        entry_points = [
            command for command in existing if command.get("type") == _ENTRY_POINT_COMMAND_TYPE
        ]
        if not entry_points:
            raise
        local_commands = target.tree._get_all_commands(guild=None)
        translator = target.tree.translator
        if translator:
            payload = [
                await command.get_translated_payload(target.tree, translator)
                for command in local_commands
            ]
        else:
            payload = [command.to_dict(target.tree) for command in local_commands]
        payload.extend(entry_points)
        data = await target.http.bulk_upsert_global_commands(
            target.application_id, payload=payload
        )
        return [app_commands.AppCommand(data=item, state=target.tree._state) for item in data]


@client.event
async def on_ready():
    try:
        synced = await _sync_commands(client)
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
    print(f"[AUTONOMY]: {autonomy.startup_summary()}")
    reminder_scheduler.start(client)
    canvas_scheduler.start(client)
    if MESSAGE_INDEX_AUTO_BACKFILL and (
        client._backfill_task is None or client._backfill_task.done()
    ):
        client._backfill_task = asyncio.create_task(_backfill_message_index())


@client.tree.command(name="autonomy", description="pause, resume, or check nabemono's autonomous replies")
@app_commands.choices(action=[
    app_commands.Choice(name="status", value="status"),
    app_commands.Choice(name="pause", value="pause"),
    app_commands.Choice(name="resume", value="resume"),
])
async def autonomy_command(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if not is_owner(interaction.user):
        await interaction.response.send_message("uhh.. who are you?", ephemeral=True)
        return
    if action.value == "pause":
        autonomy.paused = True
    elif action.value == "resume":
        autonomy.paused = False
    await interaction.response.send_message(autonomy.status(), ephemeral=True)


@client.tree.command(name="clear", description="clears nabemono's short term memory.")
async def clear(interaction: discord.Interaction):
    if not is_owner(interaction.user):
        await interaction.response.send_message("i don't want to forget!!")
        return
    response_memory.clear()
    autonomy.forget()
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


@client.tree.command(name="analytics", description="view recent response analytics")
async def analytics(interaction: discord.Interaction, limit: int = 5):
    if not is_owner(interaction.user):
        await interaction.response.send_message("uhh.. who are you?")
        return

    records = analytics_store.get_recent(limit=max(1, min(limit, 10)))
    if not records:
        await interaction.response.send_message("nothing recorded yet")
        return

    lines = []
    for record in records:
        lines.append(
            f"#{record.message_id} req={record.request_message_id} model={record.model} "
            f"tok={record.total_tokens} latency={record.latency_ms}ms"
            f"{' interim' if record.is_interim else ''}"
        )

    await interaction.response.send_message("\n".join(lines))


def _format_info_message(record):
    cache_pct = (record.cached_tokens / record.input_tokens * 100) if record.input_tokens else 0.0
    return (
        f"```Message #{record.message_id}\n"
        f"{'Interim: yes\n' if record.is_interim else ''}"
        f"Requested by #{record.request_message_id}\n"
        f"Completed by {record.model}\n\n"
        f"Input: {record.input_tokens} ({record.cached_tokens} cached, {cache_pct:.0f}%)\n"
        f"Output: {record.output_tokens}\n"
        f"Thought: {record.thought_tokens}\n"
        f"Tool: {record.tool_tokens}\n"
        f"Total: {record.total_tokens}\n\n"
        f"{record.tool_steps} function calls\n"
        f"Latency: {record.latency_ms}ms\n```"
    )


def _format_autonomy_info_message(message_id, records):
    lines = [f"Message #{message_id} autonomy"]
    models = list(dict.fromkeys(record.model for record in records if record.model))
    if models:
        lines.append(f"Model: {', '.join(models)}")

    for record in records:
        lines.append("")
        lines.append(
            f"{record.kind} check: p(yes)={record.confidence:.2f} "
            f"(threshold {record.threshold:.2f}) -> {record.outcome}"
        )
        if record.target_message_id is not None:
            details = []
            if record.target_probability is not None:
                details.append(f"p={record.target_probability:.2f}")
            if (
                record.target_message_id != message_id
                and record.message_id == message_id
                and record.message_target_probability is not None
            ):
                details.append(f"this msg p={record.message_target_probability:.2f}")
            suffix = f" ({', '.join(details)})" if details else ""
            lines.append(f"  Target: #{record.target_message_id}{suffix}")
        elif record.message_target_probability is not None:
            lines.append(f"  Target p: {record.message_target_probability:.2f}")
        if record.message_id != message_id:
            lines.append(f"  Triggered by: #{record.message_id}")

    body = "\n".join(lines)
    if len(body) > 1990:
        body = body[:1987] + "..."
    return f"```{body}\n```"


_INFO_COMMANDS = frozenset({"info", "info -thought", "info -tool", "info -autonomy"})
_info_response_message_ids: set[int] = set()


def _record_info_response(sent):
    sent_id = getattr(sent, "id", None)
    if isinstance(sent_id, int):
        _info_response_message_ids.add(sent_id)
        # Keep the tracking set bounded if gateway events are missed.
        if len(_info_response_message_ids) > 200:
            _info_response_message_ids.clear()
            _info_response_message_ids.add(sent_id)


async def _send_info_message(channel, content):
    sent = await channel.send(content)
    _record_info_response(sent)
    return sent


async def _send_detail(channel, heading, details):
    prefix = f"{heading}\n"
    chunk_size = 2000 - len(prefix)
    for start in range(0, len(details), chunk_size):
        await _send_info_message(channel, prefix + details[start : start + chunk_size])


@client.event
async def on_message(message):
    # -------- SKIP INFO ANALYTICS RESPONSES --------
    if message.author == client.user:
        if getattr(message, "id", None) in _info_response_message_ids:
            _info_response_message_ids.discard(message.id)
            return
        try:
            await asyncio.to_thread(message_index.upsert_message, message)
        except Exception as error:
            print(f"[MESSAGE INDEX ERROR]: upsert {getattr(message, 'id', '?')}: {error}")
        return  # nabemono's messages are stored in memory during response generation

    # -------- VERBAL COMMANDS (EXCLUDED FROM CONTEXT) --------
    info_command = " ".join(message.content.lower().split())
    if message.reference and info_command in _INFO_COMMANDS:
        if message.reference.resolved:
            replied_message = message.reference.resolved
        else:
            replied_message = await message.channel.fetch_message(
                message.reference.message_id
            )
        if info_command == "info -autonomy":
            if getattr(replied_message, "author", None) == client.user:
                return
            records = autonomy_analytics_store.find_by_message_id(
                message.reference.message_id
            )
            if not records:
                await _send_info_message(message.channel, "No records")
                return
            content = _format_autonomy_info_message(
                message.reference.message_id, records
            )
            async with message.channel.typing():
                await _send_info_message(message.channel, content)
            return
        if replied_message.author != client.user:
            return

        record = analytics_store.find_by_message_id(message.reference.message_id)
        if not record:
            await _send_info_message(message.channel, "no metrics found for this message")
            return
        if info_command == "info -thought":
            details = "\n\n---\n\n".join(record.thought_signatures)
            await _send_detail(
                message.channel,
                f"thoughts for message #{record.message_id}",
                details or "no thought signatures recorded",
            )
            return
        if info_command == "info -tool":
            details = json.dumps(
                record.tool_results,
                ensure_ascii=False,
                indent=2,
            )
            await _send_detail(
                message.channel,
                f"tools for message #{record.message_id}",
                details if record.tool_results else "no tool calls recorded",
            )
            return
        content = _format_info_message(record)
        async with message.channel.typing():
            await _send_info_message(message.channel, content)
        return

    # -------- INDEX FOR FULL-TEXT SEARCH --------
    try:
        await asyncio.to_thread(message_index.upsert_message, message)
    except Exception as error:
        print(f"[MESSAGE INDEX ERROR]: upsert {getattr(message, 'id', '?')}: {error}")

    # -------- ADD TO SHORT-TERM MEMORY --------
    await response_memory.add_message(message)


    # -------- MESSAGE CHECKS --------
    # Deterministic checks for messages. Usually ignored, but can trigger specific responses.
    
    if message.author.bot: # ignore any bot messages
        return

    if message.content.lower().startswith("yo betanine"):
        if message.channel.id not in CHANNEL_IDS:
            return
        sticker = discord.utils.get(message.guild.stickers, id=1485928821038383314)
        await message.channel.send(stickers=[sticker])
        return
    
    if message.content.lower().startswith("!"):
        return

    is_mention = message.guild is None or client.user in message.mentions
    if not is_mention:
        # In any channel, a non-mention arriving while an uncommitted reply is
        # in-flight may clarify, correct, or retract it.
        if turn_coordinator.has_interruptible_turn(message.channel.id):
            turn_coordinator.submit_message(message, mentioned=False)
        # In autonomy channels, the decision model may still join in or follow up.
        autonomy.observe(message, replying_to_bot=_replies_to_nabemono(message))
        return

    # -------- SEND RESPONSE --------
    turn_coordinator.submit_message(message, mentioned=True)


def _replies_to_nabemono(message):
    """Whether message is a Discord reply to one of nabemono's own messages."""
    reference = getattr(message, "reference", None)
    resolved = getattr(reference, "resolved", None)
    return bool(resolved is not None and getattr(resolved, "author", None) == client.user)


def _has_newer_messages(anchor_message):
    messages = response_memory.get_messages(anchor_message.channel.id)
    return any(message.id > anchor_message.id for message in messages)


async def _reply_turn(turn):
    """Answer one turn in its channel. autonomous is the kind of unprompted reply:
    "reply" (someone talked to nabemono without an @-mention) is answered like a
    mention; "join" (nabemono joined uninvited) gets the restricted prompt and
    tools and doesn't touch the author's affection."""
    await _send_reply(turn)

    if turn.autonomous and turn.autonomous != "reply":
        return
    affection = await affection_classifier(turn.owner_message)
    if affection is not None:
        update_affection(turn.owner_message.author.name, affection)


async def _send_reply(turn):
    message = turn.owner_message
    anchor = turn.anchor_message
    affection_state = affection_check(get_affection(message.author.name))
    async with message.channel.typing():
        reply_messages, analytics_info = await get_response(
            message,
            affection_state,
            response_memory,
            autonomous=turn.autonomous,
            anchor_message=anchor,
            exclude_message_ids=turn.exclude_message_ids,
            on_commit=turn.mark_committed,
        )
        turn.mark_committed()
        for interim in analytics_info.get("interim_messages") or []:
            _store_response_analytics(
                int(interim["message_id"]),
                _analytics_timestamp(interim.get("created_at")),
                message,
                analytics_info,
                is_interim=True,
            )
        # split_reply keeps every message within Discord's length limit.
        # Use a Discord reply on the first chunk when newer messages arrived
        # after this turn's anchor so it's clear which message is being answered.
        use_discord_reply = _has_newer_messages(anchor) and hasattr(message, "reply")
        reply_attachments = list(analytics_info.get("reply_attachments") or [])
        response_messages = []
        for index, reply_message in enumerate(reply_messages):
            attach = (
                reply_attachments[0]
                if reply_attachments and index == len(reply_messages) - 1
                else None
            )
            send_kwargs = {}
            if attach is not None:
                if attach.embed is not None:
                    send_kwargs["embed"] = attach.embed
                if attach.view is not None:
                    send_kwargs["view"] = attach.view
            if index == 0 and use_discord_reply:
                try:
                    sent_message = await message.reply(
                        reply_message, mention_author=False, **send_kwargs
                    )
                except discord.HTTPException:
                    sent_message = await message.channel.send(
                        reply_message, **send_kwargs
                    )
            else:
                sent_message = await message.channel.send(reply_message, **send_kwargs)
            if attach is not None and attach.view is not None and hasattr(attach.view, "message"):
                attach.view.message = sent_message
            response_messages.append(sent_message)

        extra_attachments = reply_attachments[1:] if reply_messages else reply_attachments
        for extra_index, attach in enumerate(extra_attachments):
            send_kwargs = {}
            if attach.embed is not None:
                send_kwargs["embed"] = attach.embed
            if attach.view is not None:
                send_kwargs["view"] = attach.view
            if not send_kwargs:
                continue
            if not reply_messages and extra_index == 0 and use_discord_reply:
                try:
                    sent_message = await message.reply(
                        mention_author=False, **send_kwargs
                    )
                except discord.HTTPException:
                    sent_message = await message.channel.send(**send_kwargs)
            else:
                sent_message = await message.channel.send(**send_kwargs)
            if attach.view is not None and hasattr(attach.view, "message"):
                attach.view.message = sent_message
            response_messages.append(sent_message)

        if response_messages:
            for response_message in response_messages:
                _store_response_analytics(
                    response_message.id,
                    response_message.created_at or datetime.now(timezone.utc),
                    message,
                    analytics_info,
                )
        elif not analytics_info.get("interim_messages"):
            _store_response_analytics(
                message.id,
                datetime.now(timezone.utc),
                message,
                analytics_info,
            )


@client.event
async def on_raw_reaction_add(payload):
    await reaction_manager.handle_raw_reaction_add(client, payload)


@client.event
async def on_raw_message_edit(payload):
    try:
        channel = client.get_channel(payload.channel_id)
        await asyncio.to_thread(
            message_index.handle_raw_message_edit,
            payload,
            channel=channel,
        )
    except Exception as error:
        print(f"[MESSAGE INDEX ERROR]: edit {getattr(payload, 'message_id', '?')}: {error}")


@client.event
async def on_raw_message_delete(payload):
    try:
        await asyncio.to_thread(message_index.handle_raw_message_delete, payload)
    except Exception as error:
        print(f"[MESSAGE INDEX ERROR]: delete {getattr(payload, 'message_id', '?')}: {error}")


@client.event
async def on_raw_bulk_message_delete(payload):
    try:
        await asyncio.to_thread(message_index.handle_raw_bulk_message_delete, payload)
    except Exception as error:
        print(f"[MESSAGE INDEX ERROR]: bulk delete: {error}")


async def _backfill_message_index():
    try:
        indexed = await message_index.backfill_client(
            client,
            limit=MESSAGE_INDEX_BACKFILL_LIMIT,
        )
        print(f"[MESSAGE INDEX]: ready ({indexed} messages synced)")
    except asyncio.CancelledError:
        raise
    except Exception as error:
        print(f"[MESSAGE INDEX ERROR]: backfill: {error}")


def run_bot():
    client.run(TOKEN)
