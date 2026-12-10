from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
from collections.abc import Collection, Iterable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import discord

from src.config import (
    MESSAGE_INDEX_BACKFILL_BATCH,
    MESSAGE_INDEX_BACKFILL_LIMIT,
    MESSAGE_INDEX_DB_PATH,
)


VALID_HAS_FILTERS = frozenset({"image", "file", "link", "embed", "video"})
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".avif"})
_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"})
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"<@!?(\d+)>")
_FTS_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')

MAX_SEARCH_LIMIT = 100
DEFAULT_SEARCH_LIMIT = 25


def _utcnow_ts() -> float:
    return datetime.now(timezone.utc).timestamp()


def _ts_to_iso(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def _parse_timestamp(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    text = str(value).strip()
    if not text:
        return None
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _parse_bound(value: Any) -> tuple[Literal["id", "time"], int | float] | None:
    """Parse a before/after filter into either a Discord snowflake ID or UTC timestamp."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        ts = _parse_timestamp(value)
        return ("time", ts) if ts is not None else None
    if isinstance(value, int):
        return ("id", value)
    if isinstance(value, float):
        return ("time", value)
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit() and len(text) >= 17:
        return ("id", int(text))
    ts = _parse_timestamp(text)
    return ("time", ts) if ts is not None else None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_attachments(raw_attachments: Any) -> tuple[list[dict[str, Any]], str, bool, bool, bool]:
    items: list[dict[str, Any]] = []
    names: list[str] = []
    has_image = False
    has_video = False

    for raw in raw_attachments or []:
        filename = str(_get(raw, "filename", "") or "").strip()
        content_type = str(_get(raw, "content_type", "") or "").strip().lower()
        url = str(_get(raw, "url", "") or "").strip()
        attachment_id = _get(raw, "id")
        entry: dict[str, Any] = {"filename": filename or "attachment"}
        if attachment_id is not None:
            entry["id"] = int(attachment_id)
        if content_type:
            entry["content_type"] = content_type
        if url:
            entry["url"] = url
        items.append(entry)
        if filename:
            names.append(filename)

        ext = Path(filename.lower()).suffix if filename else ""
        if content_type.startswith("image/") or ext in _IMAGE_EXTENSIONS:
            has_image = True
        if content_type.startswith("video/") or ext in _VIDEO_EXTENSIONS:
            has_video = True

    return items, " ".join(names), bool(items), has_image, has_video


def _extract_embeds(raw_embeds: Any) -> tuple[list[dict[str, Any]], str, bool, bool, bool, bool]:
    items: list[dict[str, Any]] = []
    text_parts: list[str] = []
    has_image = False
    has_video = False
    has_link = False

    for raw in raw_embeds or []:
        title = str(_get(raw, "title", "") or "").strip()
        description = str(_get(raw, "description", "") or "").strip()
        url = str(_get(raw, "url", "") or "").strip()
        embed_type = str(_get(raw, "type", "") or "").strip().lower()

        entry: dict[str, Any] = {}
        if title:
            entry["title"] = title
            text_parts.append(title)
        if description:
            entry["description"] = description
            text_parts.append(description)
        if url:
            entry["url"] = url
            has_link = True

        author = _get(raw, "author")
        author_name = str(_get(author, "name", "") or "").strip() if author else ""
        if author_name:
            text_parts.append(author_name)

        footer = _get(raw, "footer")
        footer_text = str(_get(footer, "text", "") or "").strip() if footer else ""
        if footer_text:
            text_parts.append(footer_text)

        for field in _get(raw, "fields") or []:
            field_name = str(_get(field, "name", "") or "").strip()
            field_value = str(_get(field, "value", "") or "").strip()
            if field_name:
                text_parts.append(field_name)
            if field_value:
                text_parts.append(field_value)

        image = _get(raw, "image")
        thumbnail = _get(raw, "thumbnail")
        video = _get(raw, "video")
        if (
            embed_type == "image"
            or (image and _get(image, "url"))
            or (thumbnail and _get(thumbnail, "url"))
        ):
            has_image = True
        if embed_type == "video" or (video and _get(video, "url")):
            has_video = True

        if entry or embed_type:
            items.append(entry)

    return items, "\n".join(text_parts), bool(raw_embeds), has_image, has_video, has_link


def _extract_mentions(raw_mentions: Any, content: str) -> tuple[int, ...]:
    ids: list[int] = []
    seen: set[int] = set()
    for user in raw_mentions or []:
        raw_id = _get(user, "id") if not isinstance(user, (int, str)) else user
        if raw_id is None:
            continue
        try:
            user_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if user_id not in seen:
            seen.add(user_id)
            ids.append(user_id)
    for match in _MENTION_RE.finditer(content or ""):
        user_id = int(match.group(1))
        if user_id not in seen:
            seen.add(user_id)
            ids.append(user_id)
    return tuple(ids)


def build_fts5_query(raw_query: str | None) -> str | None:
    """Convert arbitrary user/LLM text into a syntax-safe SQLite FTS5 MATCH query.

    Supports quoted phrases ("exact phrase"), multi-term implicit AND, and trailing
    prefix wildcards (ramen*), while safely quoting punctuation and reserved words
    (AND/OR/NOT/NEAR) so FTS5 never raises a syntax error.
    """
    text = (raw_query or "").strip()
    if not text:
        return None

    parts: list[str] = []
    for match in _FTS_TOKEN_RE.finditer(text):
        quoted, bare = match.groups()
        if quoted is not None:
            phrase = " ".join(quoted.split())
            if any(ch.isalnum() for ch in phrase):
                escaped = phrase.replace('"', '""')
                parts.append(f'"{escaped}"')
            continue

        assert bare is not None
        prefix = bare.endswith("*") and len(bare) > 1
        stem = bare[:-1] if prefix else bare
        # Strip unmatched quotes that could otherwise break FTS5 tokenization.
        stem = stem.replace('"', "")
        if not any(ch.isalnum() for ch in stem):
            continue
        escaped = stem.replace('"', '""')
        parts.append(f'"{escaped}"*' if prefix else f'"{escaped}"')

    return " ".join(parts) if parts else None


@dataclass(frozen=True)
class IndexedMessage:
    message_id: int
    guild_id: int | None
    channel_id: int
    parent_channel_id: int | None
    channel_name: str
    author_id: int
    author_name: str
    author_display_name: str
    author_global_name: str
    author_bot: bool
    content: str
    original_content: str | None
    embed_text: str
    attachment_names: str
    created_at: float
    edited_at: float | None = None
    deleted: bool = False
    deleted_at: float | None = None
    reply_to_id: int | None = None
    pinned: bool = False
    has_image: bool = False
    has_file: bool = False
    has_link: bool = False
    has_embed: bool = False
    has_video: bool = False
    attachments: tuple[dict[str, Any], ...] = ()
    embeds: tuple[dict[str, Any], ...] = ()
    mentions: tuple[int, ...] = ()

    @property
    def has_edit_history(self) -> bool:
        return self.original_content is not None and self.original_content != self.content

    @property
    def display_author(self) -> str:
        return (
            self.author_display_name
            or self.author_global_name
            or self.author_name
            or str(self.author_id)
        )

    def format_content(self) -> str:
        """Render content with original message first, then latest edit, and deleted marker."""
        if self.has_edit_history:
            body = f"[original] {self.original_content}\n[edited] {self.content}"
        else:
            body = self.content
        if self.deleted:
            return f"[deleted]\n{body}" if "\n" in body else f"[deleted] {body}"
        return body

    def to_payload(self) -> dict[str, Any]:
        """Structured dict for tool outputs.

        On edit, emits original_content before content so the original message
        is shown first followed by the latest edited message.
        On delete, marks deleted=True while keeping the preserved content.
        """
        payload: dict[str, Any] = {
            "id": self.message_id,
            "channel_id": self.channel_id,
        }
        if self.channel_name:
            payload["channel"] = self.channel_name
        if self.guild_id is not None:
            payload["guild_id"] = self.guild_id
        payload["author_id"] = self.author_id
        payload["author"] = self.display_author
        if self.author_name and self.author_name != self.display_author:
            payload["author_username"] = self.author_name
        payload["created_at"] = _ts_to_iso(self.created_at)

        if self.has_edit_history:
            payload["edited"] = True
            if self.edited_at is not None:
                payload["edited_at"] = _ts_to_iso(self.edited_at)
            payload["original_content"] = self.original_content
            payload["content"] = self.content
        else:
            if self.edited_at is not None:
                payload["edited"] = True
                payload["edited_at"] = _ts_to_iso(self.edited_at)
            payload["content"] = self.content

        if self.deleted:
            payload["deleted"] = True
            if self.deleted_at is not None:
                payload["deleted_at"] = _ts_to_iso(self.deleted_at)
        if self.reply_to_id is not None:
            payload["reply_to"] = self.reply_to_id
        if self.pinned:
            payload["pinned"] = True
        if self.attachments:
            payload["attachments"] = [
                item.get("filename", "attachment") for item in self.attachments
            ]
        if self.embeds:
            payload["embeds"] = list(self.embeds)
        return payload


@dataclass(frozen=True)
class SearchPage:
    messages: list[IndexedMessage]
    total_matches: int
    has_more: bool
    query: str | None = None


@dataclass(frozen=True)
class ChannelSyncState:
    channel_id: int
    guild_id: int | None
    oldest_message_id: int | None
    newest_message_id: int | None
    backfill_complete: bool
    updated_at: float


def record_from_discord_message(
    message: Any,
    *,
    original_content: str | None = None,
    deleted: bool = False,
    deleted_at: float | None = None,
) -> IndexedMessage:
    """Convert a discord.Message (or duck-typed test message) into an IndexedMessage."""
    guild = getattr(message, "guild", None)
    guild_id = getattr(guild, "id", None) if guild is not None else getattr(message, "guild_id", None)
    channel = getattr(message, "channel", None)
    channel_id = getattr(channel, "id", None) if channel is not None else getattr(message, "channel_id", None)
    if channel_id is None:
        raise ValueError("message must have a channel_id")
    parent_channel_id = getattr(channel, "parent_id", None) if channel is not None else None
    channel_name = str(getattr(channel, "name", "") or "")

    author = getattr(message, "author", None)
    author_id = int(getattr(author, "id", 0))
    author_name = str(getattr(author, "name", "") or "")
    author_display_name = str(getattr(author, "display_name", "") or "")
    author_global_name = str(getattr(author, "global_name", "") or "")
    author_bot = bool(getattr(author, "bot", False))

    content = str(getattr(message, "content", "") or "")
    created_at = _parse_timestamp(getattr(message, "created_at", None)) or _utcnow_ts()
    edited_at = _parse_timestamp(getattr(message, "edited_at", None))

    reference = getattr(message, "reference", None)
    reply_to_id = getattr(reference, "message_id", None) if reference is not None else None
    pinned = bool(getattr(message, "pinned", False))

    attachments, attachment_names, has_file, att_image, att_video = _extract_attachments(
        getattr(message, "attachments", None)
    )
    embeds, embed_text, has_embed, emb_image, emb_video, emb_link = _extract_embeds(
        getattr(message, "embeds", None)
    )
    mentions = _extract_mentions(getattr(message, "mentions", None), content)

    has_link = emb_link or bool(_URL_RE.search(content)) or bool(
        original_content and _URL_RE.search(original_content)
    )
    # Only record original_content if it actually differs from current content.
    preserved_original = (
        original_content
        if original_content is not None and original_content != content
        else None
    )

    return IndexedMessage(
        message_id=int(message.id),
        guild_id=int(guild_id) if guild_id is not None else None,
        channel_id=int(channel_id),
        parent_channel_id=int(parent_channel_id) if parent_channel_id is not None else None,
        channel_name=channel_name,
        author_id=author_id,
        author_name=author_name,
        author_display_name=author_display_name,
        author_global_name=author_global_name,
        author_bot=author_bot,
        content=content,
        original_content=preserved_original,
        embed_text=embed_text,
        attachment_names=attachment_names,
        created_at=created_at,
        edited_at=edited_at,
        deleted=deleted,
        deleted_at=deleted_at,
        reply_to_id=int(reply_to_id) if reply_to_id is not None else None,
        pinned=pinned,
        has_image=att_image or emb_image,
        has_file=has_file,
        has_link=has_link,
        has_embed=has_embed,
        has_video=att_video or emb_video,
        attachments=tuple(attachments),
        embeds=tuple(embeds),
        mentions=mentions,
    )


def _record_from_raw_payload(
    message_id: int,
    data: dict[str, Any],
    *,
    channel_id: int | None = None,
    guild_id: int | None = None,
    channel_name: str = "",
    parent_channel_id: int | None = None,
) -> IndexedMessage | None:
    """Build an IndexedMessage from a raw Discord gateway payload if enough fields exist."""
    author = data.get("author")
    raw_channel_id = channel_id if channel_id is not None else data.get("channel_id")
    timestamp = data.get("timestamp")
    if not isinstance(author, dict) or raw_channel_id is None or not timestamp:
        return None

    raw_guild_id = guild_id if guild_id is not None else data.get("guild_id")
    content = str(data.get("content") or "")
    created_at = _parse_timestamp(timestamp) or _utcnow_ts()
    edited_at = _parse_timestamp(data.get("edited_timestamp"))

    member = data.get("member") if isinstance(data.get("member"), dict) else {}
    author_name = str(author.get("username") or "")
    author_global_name = str(author.get("global_name") or "")
    author_display_name = str(member.get("nick") or author_global_name or author_name)

    reference = data.get("message_reference")
    reply_to_id = (
        int(reference["message_id"])
        if isinstance(reference, dict) and reference.get("message_id")
        else None
    )

    attachments, attachment_names, has_file, att_image, att_video = _extract_attachments(
        data.get("attachments")
    )
    embeds, embed_text, has_embed, emb_image, emb_video, emb_link = _extract_embeds(
        data.get("embeds")
    )
    mentions = _extract_mentions(data.get("mentions"), content)
    has_link = emb_link or bool(_URL_RE.search(content))

    return IndexedMessage(
        message_id=int(message_id),
        guild_id=int(raw_guild_id) if raw_guild_id is not None else None,
        channel_id=int(raw_channel_id),
        parent_channel_id=int(parent_channel_id) if parent_channel_id is not None else None,
        channel_name=channel_name,
        author_id=int(author.get("id") or 0),
        author_name=author_name,
        author_display_name=author_display_name,
        author_global_name=author_global_name,
        author_bot=bool(author.get("bot", False)),
        content=content,
        original_content=None,
        embed_text=embed_text,
        attachment_names=attachment_names,
        created_at=created_at,
        edited_at=edited_at,
        deleted=False,
        deleted_at=None,
        reply_to_id=reply_to_id,
        pinned=bool(data.get("pinned", False)),
        has_image=att_image or emb_image,
        has_file=has_file,
        has_link=has_link,
        has_embed=has_embed,
        has_video=att_video or emb_video,
        attachments=tuple(attachments),
        embeds=tuple(embeds),
        mentions=mentions,
    )


class MessageIndexStore:
    """Local SQLite FTS5 index of Discord messages with edit/delete preservation."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or MESSAGE_INDEX_DB_PATH)
        self._write_lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _ensure_db(self) -> None:
        if self._initialized:
            return
        with self._write_lock:
            if self._initialized:
                return
            with closing(self._connect()) as connection, connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        message_id INTEGER PRIMARY KEY,
                        guild_id INTEGER,
                        channel_id INTEGER NOT NULL,
                        parent_channel_id INTEGER,
                        channel_name TEXT NOT NULL DEFAULT '',
                        author_id INTEGER NOT NULL,
                        author_name TEXT NOT NULL DEFAULT '',
                        author_display_name TEXT NOT NULL DEFAULT '',
                        author_global_name TEXT NOT NULL DEFAULT '',
                        author_bot INTEGER NOT NULL DEFAULT 0,
                        content TEXT NOT NULL DEFAULT '',
                        original_content TEXT,
                        embed_text TEXT NOT NULL DEFAULT '',
                        attachment_names TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        edited_at REAL,
                        deleted INTEGER NOT NULL DEFAULT 0,
                        deleted_at REAL,
                        reply_to_id INTEGER,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        has_image INTEGER NOT NULL DEFAULT 0,
                        has_file INTEGER NOT NULL DEFAULT 0,
                        has_link INTEGER NOT NULL DEFAULT 0,
                        has_embed INTEGER NOT NULL DEFAULT 0,
                        has_video INTEGER NOT NULL DEFAULT 0,
                        attachments_json TEXT NOT NULL DEFAULT '[]',
                        embeds_json TEXT NOT NULL DEFAULT '[]',
                        mentions_json TEXT NOT NULL DEFAULT '[]'
                    );

                    CREATE TABLE IF NOT EXISTS message_mentions (
                        message_id INTEGER NOT NULL
                            REFERENCES messages(message_id) ON DELETE CASCADE,
                        user_id INTEGER NOT NULL,
                        PRIMARY KEY (message_id, user_id)
                    );

                    CREATE TABLE IF NOT EXISTS channel_sync_state (
                        channel_id INTEGER PRIMARY KEY,
                        guild_id INTEGER,
                        oldest_message_id INTEGER,
                        newest_message_id INTEGER,
                        backfill_complete INTEGER NOT NULL DEFAULT 0,
                        updated_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_messages_channel_time
                        ON messages(channel_id, created_at DESC, message_id DESC);
                    CREATE INDEX IF NOT EXISTS idx_messages_parent_time
                        ON messages(parent_channel_id, created_at DESC, message_id DESC);
                    CREATE INDEX IF NOT EXISTS idx_messages_guild_time
                        ON messages(guild_id, created_at DESC, message_id DESC);
                    CREATE INDEX IF NOT EXISTS idx_messages_author_time
                        ON messages(author_id, created_at DESC, message_id DESC);
                    CREATE INDEX IF NOT EXISTS idx_messages_guild_pinned
                        ON messages(guild_id, pinned, created_at DESC) WHERE pinned = 1;
                    CREATE INDEX IF NOT EXISTS idx_message_mentions_user
                        ON message_mentions(user_id, message_id DESC);

                    CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                        content,
                        original_content,
                        embed_text,
                        attachment_names,
                        content='messages',
                        content_rowid='message_id',
                        tokenize='unicode61 remove_diacritics 2'
                    );

                    CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                        INSERT INTO messages_fts(
                            rowid, content, original_content, embed_text, attachment_names
                        ) VALUES (
                            new.message_id,
                            new.content,
                            new.original_content,
                            new.embed_text,
                            new.attachment_names
                        );
                    END;

                    CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
                        INSERT INTO messages_fts(
                            messages_fts, rowid, content, original_content, embed_text, attachment_names
                        ) VALUES (
                            'delete',
                            old.message_id,
                            old.content,
                            old.original_content,
                            old.embed_text,
                            old.attachment_names
                        );
                    END;

                    CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages
                    WHEN old.content IS NOT new.content
                      OR old.original_content IS NOT new.original_content
                      OR old.embed_text IS NOT new.embed_text
                      OR old.attachment_names IS NOT new.attachment_names
                    BEGIN
                        INSERT INTO messages_fts(
                            messages_fts, rowid, content, original_content, embed_text, attachment_names
                        ) VALUES (
                            'delete',
                            old.message_id,
                            old.content,
                            old.original_content,
                            old.embed_text,
                            old.attachment_names
                        );
                        INSERT INTO messages_fts(
                            rowid, content, original_content, embed_text, attachment_names
                        ) VALUES (
                            new.message_id,
                            new.content,
                            new.original_content,
                            new.embed_text,
                            new.attachment_names
                        );
                    END;
                    """
                )
            self._initialized = True

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> IndexedMessage:
        try:
            attachments = tuple(json.loads(row["attachments_json"] or "[]"))
        except json.JSONDecodeError:
            attachments = ()
        try:
            embeds = tuple(json.loads(row["embeds_json"] or "[]"))
        except json.JSONDecodeError:
            embeds = ()
        try:
            mentions = tuple(int(uid) for uid in json.loads(row["mentions_json"] or "[]"))
        except (json.JSONDecodeError, TypeError, ValueError):
            mentions = ()

        return IndexedMessage(
            message_id=row["message_id"],
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
            parent_channel_id=row["parent_channel_id"],
            channel_name=row["channel_name"],
            author_id=row["author_id"],
            author_name=row["author_name"],
            author_display_name=row["author_display_name"],
            author_global_name=row["author_global_name"],
            author_bot=bool(row["author_bot"]),
            content=row["content"],
            original_content=row["original_content"],
            embed_text=row["embed_text"],
            attachment_names=row["attachment_names"],
            created_at=row["created_at"],
            edited_at=row["edited_at"],
            deleted=bool(row["deleted"]),
            deleted_at=row["deleted_at"],
            reply_to_id=row["reply_to_id"],
            pinned=bool(row["pinned"]),
            has_image=bool(row["has_image"]),
            has_file=bool(row["has_file"]),
            has_link=bool(row["has_link"]),
            has_embed=bool(row["has_embed"]),
            has_video=bool(row["has_video"]),
            attachments=attachments,
            embeds=embeds,
            mentions=mentions,
        )

    @staticmethod
    def _upsert_record_in_tx(connection: sqlite3.Connection, record: IndexedMessage) -> None:
        connection.execute(
            """
            INSERT INTO messages (
                message_id, guild_id, channel_id, parent_channel_id, channel_name,
                author_id, author_name, author_display_name, author_global_name, author_bot,
                content, original_content, embed_text, attachment_names,
                created_at, edited_at, deleted, deleted_at,
                reply_to_id, pinned,
                has_image, has_file, has_link, has_embed, has_video,
                attachments_json, embeds_json, mentions_json
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?
            )
            ON CONFLICT(message_id) DO UPDATE SET
                guild_id = COALESCE(excluded.guild_id, messages.guild_id),
                parent_channel_id = COALESCE(excluded.parent_channel_id, messages.parent_channel_id),
                channel_name = CASE
                    WHEN excluded.channel_name != '' THEN excluded.channel_name
                    ELSE messages.channel_name
                END,
                author_name = CASE
                    WHEN excluded.author_name != '' THEN excluded.author_name
                    ELSE messages.author_name
                END,
                author_display_name = CASE
                    WHEN excluded.author_display_name != '' THEN excluded.author_display_name
                    ELSE messages.author_display_name
                END,
                author_global_name = CASE
                    WHEN excluded.author_global_name != '' THEN excluded.author_global_name
                    ELSE messages.author_global_name
                END,
                original_content = CASE
                    WHEN messages.original_content IS NOT NULL THEN messages.original_content
                    WHEN excluded.original_content IS NOT NULL THEN excluded.original_content
                    WHEN messages.content IS NOT excluded.content THEN messages.content
                    ELSE NULL
                END,
                content = excluded.content,
                embed_text = excluded.embed_text,
                attachment_names = excluded.attachment_names,
                edited_at = COALESCE(excluded.edited_at, messages.edited_at),
                deleted = MAX(messages.deleted, excluded.deleted),
                deleted_at = COALESCE(messages.deleted_at, excluded.deleted_at),
                reply_to_id = COALESCE(excluded.reply_to_id, messages.reply_to_id),
                pinned = excluded.pinned,
                has_image = excluded.has_image,
                has_file = excluded.has_file,
                has_link = MAX(messages.has_link, excluded.has_link),
                has_embed = excluded.has_embed,
                has_video = excluded.has_video,
                attachments_json = excluded.attachments_json,
                embeds_json = excluded.embeds_json,
                mentions_json = excluded.mentions_json
            """,
            (
                record.message_id,
                record.guild_id,
                record.channel_id,
                record.parent_channel_id,
                record.channel_name,
                record.author_id,
                record.author_name,
                record.author_display_name,
                record.author_global_name,
                int(record.author_bot),
                record.content,
                record.original_content,
                record.embed_text,
                record.attachment_names,
                record.created_at,
                record.edited_at,
                int(record.deleted),
                record.deleted_at,
                record.reply_to_id,
                int(record.pinned),
                int(record.has_image),
                int(record.has_file),
                int(record.has_link),
                int(record.has_embed),
                int(record.has_video),
                json.dumps(list(record.attachments), ensure_ascii=False),
                json.dumps(list(record.embeds), ensure_ascii=False),
                json.dumps(list(record.mentions)),
            ),
        )
        connection.execute(
            "DELETE FROM message_mentions WHERE message_id = ?",
            (record.message_id,),
        )
        if record.mentions:
            connection.executemany(
                "INSERT OR IGNORE INTO message_mentions (message_id, user_id) VALUES (?, ?)",
                [(record.message_id, user_id) for user_id in record.mentions],
            )

    def upsert_record(self, record: IndexedMessage) -> IndexedMessage:
        self._ensure_db()
        with self._write_lock, closing(self._connect()) as connection, connection:
            self._upsert_record_in_tx(connection, record)
        return record

    def upsert_records(self, records: Iterable[IndexedMessage]) -> int:
        batch = list(records)
        if not batch:
            return 0
        self._ensure_db()
        with self._write_lock, closing(self._connect()) as connection, connection:
            for record in batch:
                self._upsert_record_in_tx(connection, record)
        return len(batch)

    def upsert_message(self, message: Any) -> IndexedMessage:
        record = (
            message
            if isinstance(message, IndexedMessage)
            else record_from_discord_message(message)
        )
        return self.upsert_record(record)

    def upsert_messages(self, messages: Iterable[Any]) -> int:
        records = [
            msg if isinstance(msg, IndexedMessage) else record_from_discord_message(msg)
            for msg in messages
        ]
        return self.upsert_records(records)

    def record_edit(self, before: Any | None, after: Any) -> IndexedMessage:
        """Record an edited Discord message, preserving the earliest seen content."""
        before_content = (
            str(getattr(before, "content", "") or "") if before is not None else None
        )
        record = record_from_discord_message(after, original_content=before_content)
        return self.upsert_record(record)

    def record_raw_edit(
        self,
        message_id: int,
        data: dict[str, Any],
        *,
        channel_id: int | None = None,
        guild_id: int | None = None,
        channel_name: str = "",
        parent_channel_id: int | None = None,
    ) -> bool:
        """Update an indexed message from a raw MESSAGE_UPDATE payload without wiping history.

        Returns True if a row was updated or inserted, False if the message wasn't indexed
        and the raw payload lacked enough fields to create it.
        """
        self._ensure_db()
        msg_id = int(message_id)
        with self._write_lock, closing(self._connect()) as connection, connection:
            existing = connection.execute(
                "SELECT * FROM messages WHERE message_id = ?",
                (msg_id,),
            ).fetchone()

            if existing is None:
                record = _record_from_raw_payload(
                    msg_id,
                    data,
                    channel_id=channel_id,
                    guild_id=guild_id,
                    channel_name=channel_name,
                    parent_channel_id=parent_channel_id,
                )
                if record is None:
                    return False
                self._upsert_record_in_tx(connection, record)
                return True

            current = self._row_to_record(existing)
            new_content = (
                str(data["content"] or "")
                if "content" in data
                else current.content
            )
            if current.original_content is not None:
                new_original = current.original_content
            elif new_content != current.content:
                new_original = current.content
            else:
                new_original = None

            new_edited_at = (
                _parse_timestamp(data.get("edited_timestamp")) or current.edited_at
                if "edited_timestamp" in data
                else current.edited_at
            )
            if new_content != current.content and new_edited_at is None:
                new_edited_at = _utcnow_ts()

            new_pinned = bool(data["pinned"]) if "pinned" in data else current.pinned

            if "attachments" in data:
                attachments, attachment_names, has_file, att_image, att_video = _extract_attachments(
                    data.get("attachments")
                )
            else:
                attachments = list(current.attachments)
                attachment_names = current.attachment_names
                has_file = current.has_file
                att_image = any(
                    str(item.get("content_type", "")).startswith("image/")
                    or Path(str(item.get("filename", "")).lower()).suffix in _IMAGE_EXTENSIONS
                    for item in current.attachments
                )
                att_video = any(
                    str(item.get("content_type", "")).startswith("video/")
                    or Path(str(item.get("filename", "")).lower()).suffix in _VIDEO_EXTENSIONS
                    for item in current.attachments
                )

            if "embeds" in data:
                embeds, embed_text, has_embed, emb_image, emb_video, emb_link = _extract_embeds(
                    data.get("embeds")
                )
            else:
                embeds = list(current.embeds)
                embed_text = current.embed_text
                has_embed = current.has_embed
                emb_image = current.has_image and not att_image
                emb_video = current.has_video and not att_video
                emb_link = any(item.get("url") for item in current.embeds)

            if "mentions" in data or "content" in data:
                raw_mentions = data.get("mentions") if "mentions" in data else current.mentions
                mentions = _extract_mentions(raw_mentions, new_content)
            else:
                mentions = current.mentions

            has_link = (
                current.has_link
                or emb_link
                or bool(_URL_RE.search(new_content))
                or bool(new_original and _URL_RE.search(new_original))
            )

            updated = IndexedMessage(
                message_id=current.message_id,
                guild_id=current.guild_id if current.guild_id is not None else guild_id,
                channel_id=current.channel_id,
                parent_channel_id=current.parent_channel_id or parent_channel_id,
                channel_name=current.channel_name or channel_name,
                author_id=current.author_id,
                author_name=current.author_name,
                author_display_name=current.author_display_name,
                author_global_name=current.author_global_name,
                author_bot=current.author_bot,
                content=new_content,
                original_content=new_original,
                embed_text=embed_text,
                attachment_names=attachment_names,
                created_at=current.created_at,
                edited_at=new_edited_at,
                deleted=current.deleted,
                deleted_at=current.deleted_at,
                reply_to_id=current.reply_to_id,
                pinned=new_pinned,
                has_image=att_image or emb_image,
                has_file=has_file,
                has_link=has_link,
                has_embed=has_embed,
                has_video=att_video or emb_video,
                attachments=tuple(attachments),
                embeds=tuple(embeds),
                mentions=mentions,
            )
            self._upsert_record_in_tx(connection, updated)
            return True

    def mark_deleted(self, message_id: int, *, deleted_at: float | None = None) -> bool:
        """Mark a message as deleted while keeping its original and edited content."""
        return self.mark_deleted_bulk([message_id], deleted_at=deleted_at) > 0

    def mark_deleted_bulk(
        self,
        message_ids: Iterable[int],
        *,
        deleted_at: float | None = None,
    ) -> int:
        ids = [int(mid) for mid in message_ids]
        if not ids:
            return 0
        self._ensure_db()
        ts = deleted_at if deleted_at is not None else _utcnow_ts()
        placeholders = ",".join("?" for _ in ids)
        with self._write_lock, closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                f"""
                UPDATE messages
                SET deleted = 1,
                    deleted_at = COALESCE(deleted_at, ?)
                WHERE message_id IN ({placeholders})
                """,
                [ts, *ids],
            )
            return cursor.rowcount

    def handle_raw_message_edit(self, payload: Any, *, channel: Any = None) -> bool:
        """Process a discord.RawMessageUpdateEvent without losing original content."""
        cached = getattr(payload, "cached_message", None)
        updated = getattr(payload, "message", None)
        if cached is not None and updated is not None:
            self.record_edit(cached, updated)
            return True

        data = getattr(payload, "data", None)
        if not isinstance(data, dict):
            return False
        channel_name = str(getattr(channel, "name", "") or "") if channel is not None else ""
        parent_channel_id = (
            getattr(channel, "parent_id", None) if channel is not None else None
        )
        return self.record_raw_edit(
            int(payload.message_id),
            data,
            channel_id=getattr(payload, "channel_id", None),
            guild_id=getattr(payload, "guild_id", None),
            channel_name=channel_name,
            parent_channel_id=parent_channel_id,
        )

    def handle_raw_message_delete(
        self,
        payload: Any,
        *,
        deleted_at: float | None = None,
    ) -> bool:
        """Process a discord.RawMessageDeleteEvent, preserving content and marking deleted."""
        ts = deleted_at if deleted_at is not None else _utcnow_ts()
        cached = getattr(payload, "cached_message", None)
        if cached is not None:
            record = record_from_discord_message(cached, deleted=True, deleted_at=ts)
            self.upsert_record(record)
            return True
        return self.mark_deleted(int(payload.message_id), deleted_at=ts)

    def handle_raw_bulk_message_delete(
        self,
        payload: Any,
        *,
        deleted_at: float | None = None,
    ) -> int:
        """Process a discord.RawBulkMessageDeleteEvent, preserving content and marking deleted."""
        ts = deleted_at if deleted_at is not None else _utcnow_ts()
        cached_messages = list(getattr(payload, "cached_messages", None) or [])
        if cached_messages:
            records = [
                record_from_discord_message(msg, deleted=True, deleted_at=ts)
                for msg in cached_messages
            ]
            self.upsert_records(records)
        return self.mark_deleted_bulk(getattr(payload, "message_ids", None) or [], deleted_at=ts)

    def get_message(self, message_id: int) -> IndexedMessage | None:
        self._ensure_db()
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM messages WHERE message_id = ?",
                (int(message_id),),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def find_author_id_by_name(
        self,
        name: str,
        *,
        guild_id: int | None = None,
    ) -> int | None:
        """Resolve a username/display name to a known author_id from indexed messages."""
        needle = (name or "").strip()
        if not needle:
            return None
        self._ensure_db()
        params: list[Any] = [needle, needle, needle]
        guild_clause = ""
        if guild_id is not None:
            guild_clause = "AND guild_id = ?"
            params.append(int(guild_id))
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"""
                SELECT author_id
                FROM messages
                WHERE (
                    lower(author_name) = lower(?)
                    OR lower(author_display_name) = lower(?)
                    OR lower(author_global_name) = lower(?)
                )
                {guild_clause}
                ORDER BY created_at DESC, message_id DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
        return int(row["author_id"]) if row is not None else None

    def find_author_ids_by_name(
        self,
        name: str,
        *,
        guild_id: int | None = None,
        limit: int = 5,
    ) -> list[tuple[int, str]]:
        """Resolve a username/display name to distinct (author_id, label) matches."""
        needle = (name or "").strip()
        if not needle:
            return []
        self._ensure_db()
        params: list[Any] = [needle, needle, needle]
        guild_clause = ""
        if guild_id is not None:
            guild_clause = "AND guild_id = ?"
            params.append(int(guild_id))
        params.append(max(1, int(limit)))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT
                    author_id,
                    COALESCE(
                        NULLIF(author_display_name, ''),
                        NULLIF(author_global_name, ''),
                        author_name
                    ) AS label
                FROM messages
                WHERE (
                    lower(author_name) = lower(?)
                    OR lower(author_display_name) = lower(?)
                    OR lower(author_global_name) = lower(?)
                )
                {guild_clause}
                GROUP BY author_id
                ORDER BY MAX(created_at) DESC, MAX(message_id) DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            (int(row["author_id"]), str(row["label"] or f"user {row['author_id']}"))
            for row in rows
        ]

    def find_author_name_by_id(
        self,
        author_id: int,
        *,
        guild_id: int | None = None,
    ) -> str | None:
        """Return the most recently indexed display/global/username for author_id."""
        self._ensure_db()
        params: list[Any] = [int(author_id)]
        guild_clause = ""
        if guild_id is not None:
            guild_clause = "AND guild_id = ?"
            params.append(int(guild_id))
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"""
                SELECT COALESCE(
                    NULLIF(author_display_name, ''),
                    NULLIF(author_global_name, ''),
                    NULLIF(author_name, '')
                ) AS label
                FROM messages
                WHERE author_id = ?
                {guild_clause}
                ORDER BY created_at DESC, message_id DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
        if row is None or not row["label"]:
            return None
        return str(row["label"])

    def search(
        self,
        *,
        query: str | None = None,
        guild_id: int | None = None,
        allowed_channel_ids: Collection[int] | None = None,
        channel_id: int | None = None,
        include_threads: bool = True,
        author_id: int | None = None,
        author: str | None = None,
        mentions_user_id: int | None = None,
        has: Collection[str] | None = None,
        pinned: bool | None = None,
        deleted: bool | None = None,
        before: Any = None,
        after: Any = None,
        sort: Literal["recent", "relevant"] = "recent",
        limit: int = DEFAULT_SEARCH_LIMIT,
        offset: int = 0,
    ) -> SearchPage:
        """Search indexed Discord messages with FTS5 full-text and Discord-style filters."""
        self._ensure_db()

        clamped_limit = max(1, min(int(limit or DEFAULT_SEARCH_LIMIT), MAX_SEARCH_LIMIT))
        clamped_offset = max(0, int(offset or 0))
        raw_query = (query or "").strip() or None
        fts_query = build_fts5_query(raw_query)

        if allowed_channel_ids is not None:
            allowed_list = sorted({int(cid) for cid in allowed_channel_ids})
            if not allowed_list:
                return SearchPage(messages=[], total_matches=0, has_more=False, query=raw_query)
        else:
            allowed_list = None

        # If the caller supplied a non-empty query that had no searchable terms
        # (e.g. only punctuation), return empty rather than matching everything.
        if raw_query is not None and fts_query is None:
            return SearchPage(messages=[], total_matches=0, has_more=False, query=raw_query)

        joins: list[str] = []
        where: list[str] = []
        params: list[Any] = []

        if fts_query is not None:
            joins.append("JOIN messages_fts ON messages_fts.rowid = messages.message_id")
            where.append("messages_fts MATCH ?")
            params.append(fts_query)

        if guild_id is not None:
            where.append("messages.guild_id = ?")
            params.append(int(guild_id))

        if allowed_list is not None:
            placeholders = ",".join("?" for _ in allowed_list)
            where.append(f"messages.channel_id IN ({placeholders})")
            params.extend(allowed_list)

        if channel_id is not None:
            cid = int(channel_id)
            if include_threads:
                where.append("(messages.channel_id = ? OR messages.parent_channel_id = ?)")
                params.extend([cid, cid])
            else:
                where.append("messages.channel_id = ?")
                params.append(cid)

        if author_id is not None:
            where.append("messages.author_id = ?")
            params.append(int(author_id))
        elif author is not None and str(author).strip():
            needle = str(author).strip()
            if needle.isdigit():
                where.append(
                    "(messages.author_id = ? "
                    "OR lower(messages.author_name) = lower(?) "
                    "OR lower(messages.author_display_name) = lower(?) "
                    "OR lower(messages.author_global_name) = lower(?))"
                )
                params.extend([int(needle), needle, needle, needle])
            else:
                where.append(
                    "(lower(messages.author_name) = lower(?) "
                    "OR lower(messages.author_display_name) = lower(?) "
                    "OR lower(messages.author_global_name) = lower(?))"
                )
                params.extend([needle, needle, needle])

        if mentions_user_id is not None:
            joins.append(
                "JOIN message_mentions ON message_mentions.message_id = messages.message_id"
            )
            where.append("message_mentions.user_id = ?")
            params.append(int(mentions_user_id))

        if has:
            for item in has:
                key = str(item or "").strip().lower()
                if key not in VALID_HAS_FILTERS:
                    raise ValueError(
                        f"unsupported has filter {item!r}; expected one of {sorted(VALID_HAS_FILTERS)}"
                    )
                where.append(f"messages.has_{key} = 1")

        if pinned is not None:
            where.append("messages.pinned = ?")
            params.append(1 if pinned else 0)

        if deleted is not None:
            where.append("messages.deleted = ?")
            params.append(1 if deleted else 0)

        before_bound = _parse_bound(before)
        if before_bound is not None:
            kind, value = before_bound
            where.append("messages.message_id < ?" if kind == "id" else "messages.created_at < ?")
            params.append(value)

        after_bound = _parse_bound(after)
        if after_bound is not None:
            kind, value = after_bound
            where.append("messages.message_id > ?" if kind == "id" else "messages.created_at > ?")
            params.append(value)

        join_sql = " ".join(joins)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        if sort == "relevant" and fts_query is not None:
            order_sql = (
                "ORDER BY bm25(messages_fts, 10.0, 6.0, 3.0, 2.0) ASC, "
                "messages.created_at DESC, messages.message_id DESC"
            )
        else:
            order_sql = "ORDER BY messages.created_at DESC, messages.message_id DESC"

        with closing(self._connect()) as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM messages {join_sql} {where_sql}",
                params,
            ).fetchone()[0]

            rows = connection.execute(
                f"""
                SELECT messages.*
                FROM messages
                {join_sql}
                {where_sql}
                {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, clamped_limit, clamped_offset],
            ).fetchall()

        records = [self._row_to_record(row) for row in rows]
        return SearchPage(
            messages=records,
            total_matches=int(total),
            has_more=(clamped_offset + len(records)) < int(total),
            query=raw_query,
        )

    def get_channel_sync_state(self, channel_id: int) -> ChannelSyncState | None:
        self._ensure_db()
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM channel_sync_state WHERE channel_id = ?",
                (int(channel_id),),
            ).fetchone()
        if row is None:
            return None
        return ChannelSyncState(
            channel_id=row["channel_id"],
            guild_id=row["guild_id"],
            oldest_message_id=row["oldest_message_id"],
            newest_message_id=row["newest_message_id"],
            backfill_complete=bool(row["backfill_complete"]),
            updated_at=row["updated_at"],
        )

    def update_channel_sync_state(
        self,
        channel_id: int,
        *,
        guild_id: int | None = None,
        oldest_message_id: int | None = None,
        newest_message_id: int | None = None,
        backfill_complete: bool | None = None,
    ) -> None:
        self._ensure_db()
        now = _utcnow_ts()
        with self._write_lock, closing(self._connect()) as connection, connection:
            existing = connection.execute(
                "SELECT * FROM channel_sync_state WHERE channel_id = ?",
                (int(channel_id),),
            ).fetchone()
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO channel_sync_state (
                        channel_id, guild_id, oldest_message_id, newest_message_id,
                        backfill_complete, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(channel_id),
                        int(guild_id) if guild_id is not None else None,
                        int(oldest_message_id) if oldest_message_id is not None else None,
                        int(newest_message_id) if newest_message_id is not None else None,
                        int(bool(backfill_complete)),
                        now,
                    ),
                )
            else:
                merged_oldest = existing["oldest_message_id"]
                if oldest_message_id is not None:
                    merged_oldest = (
                        min(merged_oldest, int(oldest_message_id))
                        if merged_oldest is not None
                        else int(oldest_message_id)
                    )
                merged_newest = existing["newest_message_id"]
                if newest_message_id is not None:
                    merged_newest = (
                        max(merged_newest, int(newest_message_id))
                        if merged_newest is not None
                        else int(newest_message_id)
                    )
                merged_complete = (
                    bool(backfill_complete)
                    if backfill_complete is not None
                    else bool(existing["backfill_complete"])
                )
                connection.execute(
                    """
                    UPDATE channel_sync_state
                    SET guild_id = COALESCE(?, guild_id),
                        oldest_message_id = ?,
                        newest_message_id = ?,
                        backfill_complete = ?,
                        updated_at = ?
                    WHERE channel_id = ?
                    """,
                    (
                        int(guild_id) if guild_id is not None else None,
                        merged_oldest,
                        merged_newest,
                        int(merged_complete),
                        now,
                        int(channel_id),
                    ),
                )

    def stats(self, *, guild_id: int | None = None) -> dict[str, Any]:
        self._ensure_db()
        where = "WHERE guild_id = ?" if guild_id is not None else ""
        params = (int(guild_id),) if guild_id is not None else ()
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS total_messages,
                    COUNT(DISTINCT channel_id) AS channels,
                    SUM(CASE WHEN deleted = 1 THEN 1 ELSE 0 END) AS deleted_messages,
                    SUM(CASE WHEN original_content IS NOT NULL THEN 1 ELSE 0 END) AS edited_messages,
                    MIN(created_at) AS oldest_created_at,
                    MAX(created_at) AS newest_created_at
                FROM messages
                {where}
                """,
                params,
            ).fetchone()
        return {
            "total_messages": int(row["total_messages"] or 0),
            "channels": int(row["channels"] or 0),
            "deleted_messages": int(row["deleted_messages"] or 0),
            "edited_messages": int(row["edited_messages"] or 0),
            "oldest_created_at": _ts_to_iso(row["oldest_created_at"]),
            "newest_created_at": _ts_to_iso(row["newest_created_at"]),
        }

    def rebuild_fts(self) -> None:
        self._ensure_db()
        with self._write_lock, closing(self._connect()) as connection, connection:
            connection.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")

    def check_fts_integrity(self) -> None:
        """Raise sqlite3.DatabaseError if the FTS5 index diverges from messages."""
        self._ensure_db()
        with closing(self._connect()) as connection:
            connection.execute("INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')")

    async def backfill_channel(
        self,
        channel: Any,
        *,
        limit: int = MESSAGE_INDEX_BACKFILL_LIMIT,
        batch_size: int = MESSAGE_INDEX_BACKFILL_BATCH,
        only_newer: bool = False,
    ) -> int:
        """Fetch historical messages from one Discord channel into the FTS5 index."""
        if not hasattr(channel, "history"):
            return 0
        channel_id = int(channel.id)
        guild = getattr(channel, "guild", None)
        guild_id = int(guild.id) if guild is not None else None
        state = await asyncio.to_thread(self.get_channel_sync_state, channel_id)

        history_kwargs: dict[str, Any] = {"limit": limit}
        if only_newer and state and state.newest_message_id is not None:
            history_kwargs["after"] = discord.Object(id=state.newest_message_id)
            history_kwargs["oldest_first"] = True

        indexed = 0
        oldest_id: int | None = None
        newest_id: int | None = None
        batch: list[IndexedMessage] = []
        chunk = max(1, int(batch_size or MESSAGE_INDEX_BACKFILL_BATCH))

        async for message in channel.history(**history_kwargs):
            record = record_from_discord_message(message)
            batch.append(record)
            oldest_id = record.message_id if oldest_id is None else min(oldest_id, record.message_id)
            newest_id = record.message_id if newest_id is None else max(newest_id, record.message_id)
            if len(batch) >= chunk:
                indexed += await asyncio.to_thread(self.upsert_records, batch)
                batch.clear()

        if batch:
            indexed += await asyncio.to_thread(self.upsert_records, batch)

        await asyncio.to_thread(
            self.update_channel_sync_state,
            channel_id,
            guild_id=guild_id,
            oldest_message_id=oldest_id,
            newest_message_id=newest_id,
            backfill_complete=True if not only_newer else (state.backfill_complete if state else False),
        )
        return indexed

    async def backfill_client(
        self,
        client: Any,
        *,
        limit: int = MESSAGE_INDEX_BACKFILL_LIMIT,
    ) -> int:
        """Backfill or catch up all readable text channels and active threads for a bot."""
        if limit <= 0:
            return 0
        total = 0
        for guild in getattr(client, "guilds", None) or []:
            me = getattr(guild, "me", None)
            channels: list[Any] = list(getattr(guild, "text_channels", None) or [])
            channels.extend(getattr(guild, "threads", None) or [])
            for channel in channels:
                if me is not None and hasattr(channel, "permissions_for"):
                    perms = channel.permissions_for(me)
                    if not (perms.view_channel and perms.read_message_history):
                        continue
                state = await asyncio.to_thread(self.get_channel_sync_state, int(channel.id))
                only_newer = bool(state and state.backfill_complete)
                try:
                    total += await self.backfill_channel(
                        channel,
                        limit=limit,
                        only_newer=only_newer,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    print(f"[MESSAGE INDEX]: skipping #{getattr(channel, 'name', channel.id)}: {error}")
        return total


message_index = MessageIndexStore()
