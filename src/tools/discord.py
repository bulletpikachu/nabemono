from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

import discord

from src.config import (
    CHANNEL_HISTORY_DEFAULT_LIMIT,
    CHANNEL_HISTORY_MAX_CHARS,
    CHANNEL_HISTORY_MAX_RESULTS,
    CHANNEL_HISTORY_MAX_SCAN,
    DISCORD_SEARCH_DEFAULT_LIMIT,
    DISCORD_SEARCH_MAX_CHARS,
    DISCORD_SEARCH_MAX_RESULTS,
)
from src.message_index import VALID_HAS_FILTERS, message_index
from src.tool_registry import tool


_CHANNEL_MENTION_RE = re.compile(r"^<#(\d+)>$")
_USER_MENTION_RE = re.compile(r"^<@!?(\d+)>$")

VALID_CONTEXT_SECTIONS = (
    "channels",
    "threads",
    "voice",
    "online",
    "roles",
    "emojis",
    "stickers",
)
DEFAULT_CONTEXT_SECTIONS = ("channels", "threads", "voice")
MAX_TOPIC_CHARS = 200
MAX_ONLINE_MEMBERS = 50
MAX_ROLES = 50
MAX_EMOJIS = 100
MAX_STICKERS = 50


@tool(
    description=(
        "Send a short Discord message to the user before continuing with other tools. "
        "Use this to acknowledge a lookup or longer task, such as 'give me a second'. "
        "Call this before other tools in the same turn. Do not use this for the final answer."
    ),
    parameters={
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "The short message to send immediately",
            }
        },
        "required": ["message"],
    },
    committing=False,
)
async def interim_message(original_message: Any, message: str) -> str:
    print("[TOOL] interim_message")
    text = (message or "").strip()
    if not text:
        raise ValueError("message must not be empty")
    if len(text) > 1900:
        text = text[:1900]

    sent = await original_message.channel.send(text)
    from src.response import record_interim_message

    record_interim_message(sent)

    created_at = sent.created_at or datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)

    return json.dumps(
        {
            "status": "sent",
            "message_id": sent.id,
            "channel_id": original_message.channel.id,
            "created_at": created_at.isoformat(),
        },
        ensure_ascii=False,
    )


def _requester_member(original_message: Any) -> Any:
    author = getattr(original_message, "author", None)
    guild = getattr(original_message, "guild", None)
    if guild is not None and author is not None:
        get_member = getattr(guild, "get_member", None)
        author_id = getattr(author, "id", None)
        if callable(get_member) and author_id is not None:
            member = get_member(author_id)
            if member is not None:
                return member
    return author


def _bot_member(original_message: Any) -> Any:
    guild = getattr(original_message, "guild", None)
    return getattr(guild, "me", None) if guild is not None else None


def can_view_channel(channel: Any, requester: Any, bot_member: Any = None) -> bool:
    """Whether both requester and bot can view a guild channel."""
    permissions_for = getattr(channel, "permissions_for", None)
    if not callable(permissions_for) or requester is None:
        return False
    req_perms = permissions_for(requester)
    if not getattr(req_perms, "view_channel", False):
        return False
    if bot_member is not None:
        bot_perms = permissions_for(bot_member)
        if not getattr(bot_perms, "view_channel", False):
            return False
    return True


def can_read_channel(channel: Any, requester: Any, bot_member: Any = None) -> bool:
    """Whether both requester and bot can view and read message history in a guild channel."""
    permissions_for = getattr(channel, "permissions_for", None)
    if not callable(permissions_for) or requester is None:
        return False
    req_perms = permissions_for(requester)
    if not (
        getattr(req_perms, "view_channel", False)
        and getattr(req_perms, "read_message_history", False)
    ):
        return False
    if bot_member is not None:
        bot_perms = permissions_for(bot_member)
        if not (
            getattr(bot_perms, "view_channel", False)
            and getattr(bot_perms, "read_message_history", False)
        ):
            return False
    return True


def _iter_guild_messageable_channels(guild: Any) -> list[Any]:
    seen: set[int] = set()
    ordered: list[Any] = []
    for attr in ("text_channels", "threads", "voice_channels", "stage_channels"):
        for ch in getattr(guild, attr, None) or []:
            cid = getattr(ch, "id", None)
            if cid is not None and cid not in seen:
                seen.add(cid)
                ordered.append(ch)
    return ordered


def accessible_channel_ids(original_message: Any) -> set[int]:
    """Channel IDs the requesting user (and bot) can read message history in."""
    current = getattr(original_message, "channel", None)
    guild = getattr(original_message, "guild", None)
    ids: set[int] = set()
    current_id = getattr(current, "id", None)
    if current_id is not None:
        ids.add(int(current_id))

    if guild is None:
        return ids

    requester = _requester_member(original_message)
    bot_member = _bot_member(original_message)
    for ch in _iter_guild_messageable_channels(guild):
        if can_read_channel(ch, requester, bot_member):
            ids.add(int(ch.id))
    return ids


def _normalize_channel_name(name: str) -> str:
    return re.sub(r"[\s_]+", "-", name.strip().lstrip("#").casefold())


def resolve_readable_channel(original_message: Any, channel_ref: Any) -> Any:
    """Resolve a channel reference (name, #name, <#id>, or ID) if readable by the requester."""
    current = getattr(original_message, "channel", None)
    if channel_ref is None or str(channel_ref).strip() == "":
        return current

    raw = str(channel_ref).strip()
    mention_match = _CHANNEL_MENTION_RE.match(raw)
    target_id: int | None = None
    if mention_match:
        target_id = int(mention_match.group(1))
    elif raw.isdigit():
        target_id = int(raw)

    current_id = getattr(current, "id", None)
    current_name = str(getattr(current, "name", "") or "")
    if target_id is not None and current_id is not None and int(current_id) == target_id:
        return current
    if (
        target_id is None
        and current_name
        and _normalize_channel_name(current_name) == _normalize_channel_name(raw)
    ):
        return current

    guild = getattr(original_message, "guild", None)
    if guild is None:
        raise PermissionError("Cannot access other channels from a direct message.")

    requester = _requester_member(original_message)
    bot_member = _bot_member(original_message)
    candidate = None

    if target_id is not None:
        getter = getattr(guild, "get_channel_or_thread", None) or getattr(guild, "get_channel", None)
        if callable(getter):
            candidate = getter(target_id)
        if candidate is None:
            for ch in _iter_guild_messageable_channels(guild):
                if getattr(ch, "id", None) == target_id:
                    candidate = ch
                    break
    else:
        exact_needle = raw.lstrip("#").casefold()
        norm_needle = _normalize_channel_name(raw)
        channels = _iter_guild_messageable_channels(guild)
        for ch in channels:
            ch_name = str(getattr(ch, "name", "") or "")
            if ch_name.casefold() == exact_needle and can_read_channel(ch, requester, bot_member):
                candidate = ch
                break
        if candidate is None:
            for ch in channels:
                ch_name = str(getattr(ch, "name", "") or "")
                if _normalize_channel_name(ch_name) == norm_needle and can_read_channel(
                    ch, requester, bot_member
                ):
                    candidate = ch
                    break

    if candidate is None or not can_read_channel(candidate, requester, bot_member):
        raise PermissionError(
            f"Channel {raw!r} was not found or you do not have permission to read it."
        )
    return candidate


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        value = default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("limit must be an integer")
    return max(minimum, min(maximum, number))


def _history_anchor(value: Any):
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    if isinstance(value, int):
        return discord.Object(id=value)
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit() and len(text) >= 17:
        return discord.Object(id=int(text))
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _author_name(author: Any) -> str:
    return (
        getattr(author, "display_name", None)
        or getattr(author, "global_name", None)
        or getattr(author, "name", None)
        or str(getattr(author, "id", "unknown"))
    )


def _author_matches(message: Any, author: str | None) -> bool:
    if not author:
        return True
    needle = str(author).strip().lower()
    if not needle:
        return True
    user = message.author
    candidates = [
        str(getattr(user, "id", "")),
        getattr(user, "name", "") or "",
        getattr(user, "display_name", "") or "",
        getattr(user, "global_name", "") or "",
    ]
    return any(candidate.lower() == needle for candidate in candidates if candidate)


def _message_matches_query(message: Any, query: str | None) -> bool:
    if not query:
        return True
    needle = str(query).strip().lower()
    if not needle:
        return True
    content = (message.content or "").lower()
    author = _author_name(message.author).lower()
    return needle in content or needle in author


def _chronological_key(message: Any) -> tuple[float, int]:
    created_at = getattr(message, "created_at", None)
    if isinstance(created_at, datetime):
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        ts = created_at.timestamp()
    else:
        ts = 0.0
    msg_id = getattr(message, "id", 0)
    try:
        numeric_id = int(msg_id)
    except (TypeError, ValueError):
        numeric_id = 0
    return (ts, numeric_id)


def format_channel_history(
    channel_id: Any,
    messages: Iterable[Any],
    truncated: bool = False,
    scanned: int = 0,
    query: str | None = None,
    max_chars: int = CHANNEL_HISTORY_MAX_CHARS,
    channel_name: str | None = None,
    around: Any = None,
) -> dict[str, Any]:
    remaining = max_chars
    formatted: list[dict[str, Any]] = []
    content_truncated = False
    for message in messages:
        created_at = message.created_at or datetime.now(timezone.utc)
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        content = message.content or ""
        entry: dict[str, Any] = {
            "id": message.id,
            "author": _author_name(message.author),
            "created_at": created_at.isoformat(),
            "content": content,
        }
        reference = getattr(message, "reference", None)
        reply_id = getattr(reference, "message_id", None) if reference else None
        if reply_id:
            entry["reply_to"] = reply_id
        attachments = [
            getattr(attachment, "filename", None) or "attachment"
            for attachment in (getattr(message, "attachments", None) or [])
        ]
        if attachments:
            entry["attachments"] = attachments

        encoded = json.dumps(entry, ensure_ascii=False)
        if formatted and len(encoded) > remaining:
            content_truncated = True
            break
        if len(encoded) > remaining:
            overflow = len(encoded) - remaining
            if overflow < len(content):
                entry["content"] = content[: len(content) - overflow].rstrip() + "..."
                encoded = json.dumps(entry, ensure_ascii=False)
            content_truncated = True
            if len(encoded) > remaining:
                break
        formatted.append(entry)
        remaining -= len(encoded)

    summary: dict[str, Any] = {
        "channel_id": channel_id,
        "count": len(formatted),
        "scanned": scanned,
        "messages": formatted,
    }
    if channel_name:
        summary["channel"] = channel_name
    if query:
        summary["query"] = query
    if around is not None:
        summary["around"] = str(around)
    if truncated or content_truncated:
        summary["truncated"] = True
    if not formatted:
        summary["note"] = "no matching messages found"
    return summary


@tool(
    description=(
        "Read recent messages in the current Discord channel or another channel/thread that "
        "both you and the requesting user have permission to read. Use this to scroll back in "
        "a conversation or pass around=<message_id> to view surrounding context for a hit "
        "returned by search_discord. For full-text search across the server, prefer search_discord."
    ),
    parameters={
        "type": "object",
        "properties": {
            "channel": {
                "type": "string",
                "description": "Optional channel or thread name (e.g. 'general' or '#general'), mention, or ID. Omit to read the current channel.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200,
                "description": "Maximum number of matching messages to return (default 50; max 100 when around is used)",
            },
            "query": {
                "type": "string",
                "description": "Optional case-insensitive substring filter against message text and author names",
            },
            "before": {
                "type": "string",
                "description": "Optional ISO timestamp or Discord message ID. Only return messages older than this. Do not combine with around.",
            },
            "after": {
                "type": "string",
                "description": "Optional ISO timestamp or Discord message ID. Only return messages newer than this. Do not combine with around.",
            },
            "around": {
                "type": "string",
                "description": "Optional ISO timestamp or Discord message ID. Return surrounding messages centered around this point (like jumping to a search hit). Do not combine with before or after.",
            },
            "author": {
                "type": "string",
                "description": "Optional username or user ID to restrict results to one author",
            },
        },
    },
    autonomy_allowed=True,
)
async def read_channel_history(
    original_message: Any,
    limit: int | None = None,
    query: str | None = None,
    before: str | None = None,
    after: str | None = None,
    author: str | None = None,
    channel: str | None = None,
    around: str | None = None,
) -> str:
    print("[TOOL] read_channel_history")
    if channel is not None and str(channel).strip():
        try:
            target_channel = resolve_readable_channel(original_message, channel)
        except PermissionError as error:
            return json.dumps(
                {
                    "channel": str(channel).strip(),
                    "error": str(error),
                    "note": "could not access the requested channel.",
                },
                ensure_ascii=False,
            )
    else:
        target_channel = getattr(original_message, "channel", None)

    if target_channel is None or not hasattr(target_channel, "history"):
        raise ValueError("read_channel_history can only be used in a Discord channel")

    before_anchor = _history_anchor(before)
    after_anchor = _history_anchor(after)
    around_anchor = _history_anchor(around)
    if around_anchor is not None and (before_anchor is not None or after_anchor is not None):
        raise ValueError("around cannot be combined with before or after")

    max_results = 100 if around_anchor is not None else CHANNEL_HISTORY_MAX_RESULTS
    result_limit = _clamp_int(
        limit,
        min(CHANNEL_HISTORY_DEFAULT_LIMIT, max_results),
        1,
        max_results,
    )
    query_text = (query or "").strip() or None
    author_text = (author or "").strip() or None
    scanning = bool(query_text or author_text)
    if around_anchor is not None:
        fetch_limit = min(100, result_limit if not scanning else 100)
    else:
        fetch_limit = CHANNEL_HISTORY_MAX_SCAN if scanning else result_limit

    matched = []
    scanned = 0
    try:
        history_kwargs = {
            "limit": fetch_limit,
            "before": before_anchor,
            "after": after_anchor,
        }
        if around_anchor is not None:
            history_kwargs["around"] = around_anchor
        history = target_channel.history(**history_kwargs)
        async for message in history:
            scanned += 1
            if not _author_matches(message, author_text):
                continue
            if not _message_matches_query(message, query_text):
                continue
            matched.append(message)
            if len(matched) >= result_limit:
                break
    except Exception as error:
        print(f"[TOOL] read_channel_history error: {error}")
        return json.dumps(
            {
                "channel_id": getattr(target_channel, "id", None),
                "error": str(error),
                "note": "could not read this channel's history.",
            },
            ensure_ascii=False,
        )

    matched.sort(key=_chronological_key)
    truncated = len(matched) >= result_limit or (
        scanning and scanned >= fetch_limit
    )
    return json.dumps(
        format_channel_history(
            getattr(target_channel, "id", None),
            matched,
            truncated=truncated,
            scanned=scanned,
            query=query_text,
            channel_name=getattr(target_channel, "name", None),
            around=around if around_anchor is not None else None,
        ),
        ensure_ascii=False,
    )


def _user_matches_name(user: Any, needle_casefolded: str) -> bool:
    for attr in ("name", "display_name", "global_name", "nick"):
        value = getattr(user, attr, None)
        if isinstance(value, str) and value.casefold() == needle_casefolded:
            return True
    return False


def _resolve_user_id(
    original_message: Any,
    user_ref: Any,
    *,
    index_fallback: bool = True,
) -> tuple[int | None, str | None]:
    """Resolve a user mention, ID, or name into (user_id, cleaned_name)."""
    if user_ref is None:
        return None, None
    raw = str(user_ref).strip()
    if not raw:
        return None, None

    mention = _USER_MENTION_RE.match(raw)
    if mention:
        return int(mention.group(1)), None
    if raw.isdigit():
        return int(raw), None

    cleaned = raw.lstrip("@").strip()
    if not cleaned:
        return None, None
    needle = cleaned.casefold()

    for user in getattr(original_message, "mentions", None) or []:
        if _user_matches_name(user, needle):
            return int(user.id), cleaned

    author = getattr(original_message, "author", None)
    if author is not None and _user_matches_name(author, needle):
        return int(author.id), cleaned

    guild = getattr(original_message, "guild", None)
    if guild is not None:
        for member in getattr(guild, "members", None) or []:
            if _user_matches_name(member, needle):
                return int(member.id), cleaned

    if index_fallback:
        guild_id = getattr(guild, "id", None) if guild is not None else None
        indexed_id = message_index.find_author_id_by_name(cleaned, guild_id=guild_id)
        if indexed_id is not None:
            return indexed_id, cleaned

    return None, cleaned


def _trim_text(value: str | None, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _format_search_page(
    page: Any,
    *,
    max_chars: int = DISCORD_SEARCH_MAX_CHARS,
    channel_filter: str | None = None,
) -> dict[str, Any]:
    remaining = max_chars
    entries: list[dict[str, Any]] = []
    content_truncated = False

    for record in page.messages:
        entry = record.to_payload()
        encoded = json.dumps(entry, ensure_ascii=False)
        if entries and len(encoded) > remaining:
            content_truncated = True
            break
        if len(encoded) > remaining:
            overflow = len(encoded) - remaining
            body = entry.get("content") or ""
            if overflow < len(body):
                entry["content"] = body[: len(body) - overflow].rstrip() + "..."
                encoded = json.dumps(entry, ensure_ascii=False)
            content_truncated = True
            if len(encoded) > remaining:
                break
        entries.append(entry)
        remaining -= len(encoded)

    summary: dict[str, Any] = {
        "count": len(entries),
        "total_matches": page.total_matches,
        "has_more": page.has_more or content_truncated,
        "messages": entries,
    }
    if page.query:
        summary["query"] = page.query
    if channel_filter:
        summary["channel"] = channel_filter
    if content_truncated:
        summary["truncated"] = True
    if not entries:
        summary["note"] = "no matching messages found"
    return summary


@tool(
    description=(
        "Search indexed Discord messages across channels accessible to both you and the requesting user. "
        "Supports full-text queries (including quoted phrases), author, channel, mentions, content types "
        "(image/file/link/embed/video), pinned/deleted status, and date or message-ID bounds. "
        "For edited messages, results show original_content before the latest content; deleted messages "
        "are preserved and marked deleted=true. Use read_channel_history with channel and around=<message_id> "
        "to view surrounding context for any result."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": 'Optional full-text query or "quoted phrase" matched against message text, pre-edit text, embeds, and attachment filenames',
            },
            "author": {
                "type": "string",
                "description": "Optional username, display name, mention, or user ID to filter by author",
            },
            "channel": {
                "type": "string",
                "description": "Optional channel or thread name (e.g. 'general' or '#general'), mention, or ID. Omit to search all accessible channels in the server.",
            },
            "mentions": {
                "type": "string",
                "description": "Optional username, display name, mention, or user ID to filter for messages mentioning that user",
            },
            "has": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["image", "file", "link", "embed", "video"],
                },
                "description": "Optional content-type filters; messages must match all specified types",
            },
            "pinned": {
                "type": "boolean",
                "description": "Optional: true for only pinned messages, false for only unpinned messages",
            },
            "deleted": {
                "type": "boolean",
                "description": "Optional: true for only deleted messages, false to exclude deleted messages. Omit to include both.",
            },
            "before": {
                "type": "string",
                "description": "Optional ISO timestamp or Discord message ID. Only return messages older than this.",
            },
            "after": {
                "type": "string",
                "description": "Optional ISO timestamp or Discord message ID. Only return messages newer than this.",
            },
            "sort": {
                "type": "string",
                "enum": ["recent", "relevant"],
                "description": "Sort order: 'recent' (default, newest first) or 'relevant' (BM25 relevance when query is provided)",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum number of results to return (default 20, max 50)",
            },
            "offset": {
                "type": "integer",
                "minimum": 0,
                "description": "Optional pagination offset (default 0)",
            },
        },
    },
    autonomy_allowed=True,
)
async def search_discord(
    original_message: Any,
    query: str | None = None,
    author: str | None = None,
    channel: str | None = None,
    mentions: str | None = None,
    has: Iterable[str] | str | None = None,
    pinned: bool | None = None,
    deleted: bool | None = None,
    before: str | None = None,
    after: str | None = None,
    sort: str = "recent",
    limit: int | None = None,
    offset: int = 0,
) -> str:
    print("[TOOL] search_discord")
    guild = getattr(original_message, "guild", None)
    guild_id = int(guild.id) if guild is not None else None

    target_channel = None
    channel_filter_label = None
    if channel is not None and str(channel).strip():
        try:
            target_channel = resolve_readable_channel(original_message, channel)
        except PermissionError as error:
            return json.dumps(
                {"count": 0, "total_matches": 0, "messages": [], "error": str(error)},
                ensure_ascii=False,
            )
        channel_filter_label = (
            getattr(target_channel, "name", None) or str(getattr(target_channel, "id", channel))
        )

    allowed_ids = accessible_channel_ids(original_message)
    if target_channel is not None and getattr(target_channel, "id", None) is not None:
        allowed_ids.add(int(target_channel.id))

    author_id, author_name = await asyncio.to_thread(
        _resolve_user_id, original_message, author, index_fallback=False
    )

    mentions_user_id = None
    if mentions is not None and str(mentions).strip():
        mentions_user_id, _ = await asyncio.to_thread(
            _resolve_user_id, original_message, mentions, index_fallback=True
        )
        if mentions_user_id is None:
            return json.dumps(
                {
                    "count": 0,
                    "total_matches": 0,
                    "has_more": False,
                    "messages": [],
                    "note": f"could not resolve mentioned user {mentions!r}",
                },
                ensure_ascii=False,
            )

    has_list: list[str] | None = None
    if has is not None:
        raw_has = [has] if isinstance(has, str) else list(has)
        has_list = [str(item).strip().lower() for item in raw_has if str(item).strip()]
        invalid = [item for item in has_list if item not in VALID_HAS_FILTERS]
        if invalid:
            raise ValueError(
                f"invalid has filter(s): {', '.join(invalid)}; expected one of {sorted(VALID_HAS_FILTERS)}"
            )

    sort_mode = (sort or "recent").strip().lower()
    if sort_mode not in {"recent", "relevant"}:
        sort_mode = "recent"

    try:
        clamped_limit = max(
            1,
            min(
                int(limit if limit is not None else DISCORD_SEARCH_DEFAULT_LIMIT),
                DISCORD_SEARCH_MAX_RESULTS,
            ),
        )
        clamped_offset = max(0, int(offset or 0))
    except (TypeError, ValueError):
        raise ValueError("limit and offset must be integers") from None

    page = await asyncio.to_thread(
        message_index.search,
        query=query,
        guild_id=guild_id,
        allowed_channel_ids=allowed_ids,
        channel_id=int(target_channel.id) if target_channel is not None else None,
        author_id=author_id,
        author=None if author_id is not None else author_name,
        mentions_user_id=mentions_user_id,
        has=has_list,
        pinned=pinned,
        deleted=deleted,
        before=before,
        after=after,
        sort=sort_mode,
        limit=clamped_limit,
        offset=clamped_offset,
    )

    return json.dumps(
        _format_search_page(page, channel_filter=channel_filter_label),
        ensure_ascii=False,
    )


def _format_activity(activity: Any) -> str | None:
    if activity is None:
        return None
    cls_name = type(activity).__name__
    if cls_name == "Spotify" or (
        getattr(activity, "title", None) and getattr(activity, "artist", None)
    ):
        title = getattr(activity, "title", "")
        artist = getattr(activity, "artist", "")
        return f"Listening to {title} by {artist}".strip()

    act_type = getattr(activity, "type", None)
    type_name = getattr(act_type, "name", str(act_type or "")).lower()
    name = getattr(activity, "name", None)
    state = getattr(activity, "state", None)
    details = getattr(activity, "details", None)

    if type_name == "custom":
        emoji = getattr(activity, "emoji", None)
        text = state or name or ""
        if emoji and text:
            return f"Custom status: {emoji} {text}"
        if text:
            return f"Custom status: {text}"
        return None

    prefix = {
        "playing": "Playing",
        "streaming": "Streaming",
        "listening": "Listening to",
        "watching": "Watching",
        "competing": "Competing in",
    }.get(type_name, "")

    if name:
        extra = f" ({details})" if details else ""
        return f"{prefix} {name}{extra}".strip()
    return None


def _member_brief(member: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": getattr(member, "id", None),
        "name": getattr(member, "name", ""),
    }
    display = getattr(member, "display_name", None)
    if display and display != entry["name"]:
        entry["display_name"] = display
    if getattr(member, "bot", False):
        entry["bot"] = True
    return entry


def _voice_member_brief(member: Any) -> dict[str, Any]:
    entry = _member_brief(member)
    voice = getattr(member, "voice", None)
    if voice is not None:
        flags = []
        if getattr(voice, "self_stream", False):
            flags.append("streaming")
        if getattr(voice, "self_video", False):
            flags.append("video")
        if getattr(voice, "self_deaf", False) or getattr(voice, "deaf", False):
            flags.append("deafened")
        elif getattr(voice, "self_mute", False) or getattr(voice, "mute", False):
            flags.append("muted")
        if flags:
            entry["state"] = flags
    return entry


def _channel_type_name(channel: Any) -> str:
    ch_type = getattr(channel, "type", None)
    if ch_type is None:
        return "text"
    return str(getattr(ch_type, "name", ch_type)).lower()


@tool(
    description=(
        "Inspect the current Discord server's structure and live state: accessible channels and topics, "
        "active threads, who is in voice channels, online members and their activities, roles, and "
        "custom server emojis/stickers. Only shows channels the requesting user can view. "
        "Use sections to pick what you need (defaults to channels, threads, and voice)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "sections": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": list(VALID_CONTEXT_SECTIONS),
                },
                "description": (
                    "Which sections to include: channels, threads, voice, online, roles, emojis, stickers. "
                    "Defaults to ['channels', 'threads', 'voice']."
                ),
            }
        },
    },
    autonomy_allowed=True,
)
async def get_discord_context(
    original_message: Any,
    sections: Iterable[str] | str | None = None,
) -> str:
    print("[TOOL] get_discord_context")
    current = getattr(original_message, "channel", None)
    guild = getattr(original_message, "guild", None)

    if guild is None:
        return json.dumps(
            {
                "dm": True,
                "channel_id": getattr(current, "id", None),
                "note": "This conversation is in a direct message, not a server.",
            },
            ensure_ascii=False,
        )

    if sections is None:
        requested = list(DEFAULT_CONTEXT_SECTIONS)
    else:
        raw_sections = [sections] if isinstance(sections, str) else list(sections)
        requested = [str(item).strip().lower() for item in raw_sections if str(item).strip()]
        if not requested:
            requested = list(DEFAULT_CONTEXT_SECTIONS)
        invalid = [item for item in requested if item not in VALID_CONTEXT_SECTIONS]
        if invalid:
            raise ValueError(
                f"invalid section(s): {', '.join(invalid)}; expected one of {list(VALID_CONTEXT_SECTIONS)}"
            )

    requester = _requester_member(original_message)
    bot_member = _bot_member(original_message)

    payload: dict[str, Any] = {
        "server": {
            "guild_id": getattr(guild, "id", None),
            "name": getattr(guild, "name", ""),
            "member_count": getattr(guild, "member_count", None),
            "current_channel_id": getattr(current, "id", None),
            "current_channel": getattr(current, "name", None),
        }
    }

    if "channels" in requested:
        text_like: list[Any] = list(getattr(guild, "text_channels", None) or [])
        text_like.extend(getattr(guild, "forums", None) or [])
        channels_out = []
        for ch in text_like:
            if not can_view_channel(ch, requester, bot_member):
                continue
            item: dict[str, Any] = {
                "id": ch.id,
                "name": getattr(ch, "name", ""),
                "type": _channel_type_name(ch),
                "readable": can_read_channel(ch, requester, bot_member),
            }
            category = getattr(ch, "category", None)
            if category is not None and getattr(category, "name", None):
                item["category"] = category.name
            topic = getattr(ch, "topic", None)
            if topic:
                item["topic"] = _trim_text(topic, MAX_TOPIC_CHARS)
            if getattr(ch, "nsfw", False):
                item["nsfw"] = True
            channels_out.append(item)
        payload["channels"] = channels_out

    if "threads" in requested:
        threads_out = []
        for th in getattr(guild, "threads", None) or []:
            if not can_view_channel(th, requester, bot_member):
                continue
            parent = getattr(th, "parent", None)
            item = {
                "id": th.id,
                "name": getattr(th, "name", ""),
                "parent_channel_id": getattr(th, "parent_id", None),
                "readable": can_read_channel(th, requester, bot_member),
            }
            if parent is not None and getattr(parent, "name", None):
                item["parent_channel"] = parent.name
            if getattr(th, "member_count", None) is not None:
                item["member_count"] = th.member_count
            threads_out.append(item)
        payload["threads"] = threads_out

    if "voice" in requested:
        voice_channels: list[Any] = list(getattr(guild, "voice_channels", None) or [])
        voice_channels.extend(getattr(guild, "stage_channels", None) or [])
        voice_out = []
        for vc in voice_channels:
            if not can_view_channel(vc, requester, bot_member):
                continue
            vc_members = [
                _voice_member_brief(member)
                for member in (getattr(vc, "members", None) or [])
            ]
            item = {
                "id": vc.id,
                "name": getattr(vc, "name", ""),
                "type": _channel_type_name(vc),
                "members": vc_members,
            }
            category = getattr(vc, "category", None)
            if category is not None and getattr(category, "name", None):
                item["category"] = category.name
            voice_out.append(item)
        payload["voice"] = voice_out

    if "online" in requested:
        members = list(getattr(guild, "members", None) or [])
        online_out = []
        for member in members:
            status = getattr(member, "status", None)
            status_name = str(getattr(status, "name", status or "offline")).lower()
            if status_name == "offline":
                continue
            entry = _member_brief(member)
            entry["status"] = status_name
            activities = []
            for act in getattr(member, "activities", None) or []:
                formatted = _format_activity(act)
                if formatted:
                    activities.append(formatted)
            if activities:
                entry["activities"] = activities
            online_out.append(entry)

        online_payload: dict[str, Any] = {
            "total_online": len(online_out),
            "members": online_out[:MAX_ONLINE_MEMBERS],
        }
        if len(online_out) > MAX_ONLINE_MEMBERS:
            online_payload["truncated"] = True
        member_count = getattr(guild, "member_count", None) or 0
        if member_count > 1 and len(members) <= 1:
            online_payload["note"] = (
                "Member/presence cache is limited (Discord members and presences intents may be disabled)."
            )
        elif members and not online_out:
            online_payload["note"] = (
                "No online statuses visible (Discord presences intent may be disabled)."
            )
        payload["online"] = online_payload

    if "roles" in requested:
        roles = [
            role
            for role in reversed(list(getattr(guild, "roles", None) or []))
            if not getattr(role, "is_default", lambda: getattr(role, "name", "") == "@everyone")()
        ]
        roles_out = []
        for role in roles[:MAX_ROLES]:
            item = {
                "id": role.id,
                "name": getattr(role, "name", ""),
            }
            color = getattr(role, "color", None)
            color_val = getattr(color, "value", 0) if color is not None else 0
            if color_val:
                item["color"] = f"#{color_val:06x}"
            if getattr(role, "mentionable", False):
                item["mentionable"] = True
            role_members = getattr(role, "members", None)
            if role_members is not None:
                item["member_count"] = len(role_members)
            roles_out.append(item)
        roles_payload: dict[str, Any] = {"total": len(roles), "roles": roles_out}
        if len(roles) > MAX_ROLES:
            roles_payload["truncated"] = True
        payload["roles"] = roles_payload

    if "emojis" in requested:
        emojis = [
            emoji
            for emoji in (getattr(guild, "emojis", None) or [])
            if getattr(emoji, "available", True)
        ]
        emojis_out = [
            {
                "id": emoji.id,
                "name": getattr(emoji, "name", ""),
                "animated": bool(getattr(emoji, "animated", False)),
                "syntax": f"<{'a' if getattr(emoji, 'animated', False) else ''}:{emoji.name}:{emoji.id}>",
            }
            for emoji in emojis[:MAX_EMOJIS]
        ]
        emojis_payload: dict[str, Any] = {"total": len(emojis), "emojis": emojis_out}
        if len(emojis) > MAX_EMOJIS:
            emojis_payload["truncated"] = True
        payload["emojis"] = emojis_payload

    if "stickers" in requested:
        stickers = [
            sticker
            for sticker in (getattr(guild, "stickers", None) or [])
            if getattr(sticker, "available", True)
        ]
        stickers_out = []
        for sticker in stickers[:MAX_STICKERS]:
            item = {
                "id": sticker.id,
                "name": getattr(sticker, "name", ""),
            }
            desc = getattr(sticker, "description", None)
            if desc:
                item["description"] = _trim_text(desc, 120)
            stickers_out.append(item)
        stickers_payload: dict[str, Any] = {"total": len(stickers), "stickers": stickers_out}
        if len(stickers) > MAX_STICKERS:
            stickers_payload["truncated"] = True
        payload["stickers"] = stickers_payload

    return json.dumps(payload, ensure_ascii=False)
