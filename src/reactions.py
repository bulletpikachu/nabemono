"""Autonomous emoji reactions powered by the Gemini Decisions API.

In any channel nabemono can see, once a message reaches REACTION_MIN_COUNT total
reactions, nabemono asks the Decisions API whether she should add one of her
own reaction emojis (5 custom application emojis + tomato) and which one fits
best. Functional reaction prompts (opt-ins, RSVPs, polls, votes) are skipped,
and nabemono never reacts to her own messages.
"""

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import math

import discord

from src import autonomy, gemini
from src.config import (
    GEMINI_DECISION_MODEL,
    REACTION_MAX_MESSAGE_AGE_SECONDS,
    REACTION_MIN_CONFIDENCE,
    REACTION_MIN_COUNT,
)
from src.prompts import clean_content, load_reaction_decision


@dataclass(frozen=True)
class ReactionEmoji:
    key: str
    discord_emoji: str
    description: str


REACTION_EMOJIS: tuple[ReactionEmoji, ...] = (
    ReactionEmoji(
        key="nabemono_thumbs",
        discord_emoji="nabemono_thumbs:1582672589745168414",
        description="Approval, agreement, good job, congratulating someone, or a casual thumbs up.",
    ),
    ReactionEmoji(
        key="nabemono_cool",
        discord_emoji="nabemono_cool:1582672582434365440",
        description="Something impressive, slick, confident, witty, or effortlessly cool.",
    ),
    ReactionEmoji(
        key="nabemono_surprised",
        discord_emoji="nabemono_surprised:1582672580504981614",
        description="Shock, disbelief, unexpected news, wild plot twist, or a jaw-dropping message.",
    ),
    ReactionEmoji(
        key="nabemono_angry",
        discord_emoji="nabemono_angry:1582672578919665714",
        description="Playful annoyance, indignation, outrage, teasing frustration, or someone being mean or provocative.",
    ),
    ReactionEmoji(
        key="nabemono_blush",
        discord_emoji="nabemono_blush:1582672576818454538",
        description="Flattered, sweet, wholesome, endearing, cute, or an affectionate or shy moment.",
    ),
    ReactionEmoji(
        key="tomato",
        discord_emoji="\U0001f345",
        description="Booing a terrible pun, bad joke, awful take, cringe moment, playful 'get off the stage' energy, or joining in when other users have already reacted with 🍅.",
    ),
)

EMOJIS_BY_KEY: dict[str, ReactionEmoji] = {emoji.key: emoji for emoji in REACTION_EMOJIS}

EMOJI_CHOICE_QUESTION = (
    "Which of nabemono's reaction emojis best fits the target Discord message above, "
    "taking into account the message, any surrounding context, and the existing reactions?"
)

MAX_HANDLED_MESSAGES = 2000
MAX_CONTEXT_MESSAGES = 6


def _log(text: str) -> None:
    print(f"[REACTION]: {text}")


def _debug(text: str) -> None:
    if autonomy.verbose():
        print(f"[REACTION]: {text}")


def _field(obj, name):
    """A field of an SDK response object or of a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _to_finite_float(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean_text(message) -> str:
    if getattr(message, "mentions", None):
        raw = clean_content(message)
    else:
        raw = getattr(message, "content", None) or ""
    return " ".join(raw.split())


def _describe_message_extras(message) -> list[str]:
    extras = []
    for attachment in getattr(message, "attachments", None) or []:
        name = getattr(attachment, "filename", None) or "file"
        content_type = getattr(attachment, "content_type", None) or ""
        label = "image" if content_type.startswith("image/") else "attachment"
        extras.append(f"[{label}: {name}]")
    for embed in getattr(message, "embeds", None) or []:
        parts = []
        title = (getattr(embed, "title", None) or "").strip()
        description = (getattr(embed, "description", None) or "").strip()
        if title:
            parts.append(title)
        if description:
            parts.append(" ".join(description.split())[:300])
        if parts:
            extras.append(f"[embed: {' — '.join(parts)}]")
    for sticker in getattr(message, "stickers", None) or []:
        name = getattr(sticker, "name", None)
        if name:
            extras.append(f"[sticker: {name}]")
    return extras


def format_reaction_emoji(emoji) -> str:
    if isinstance(emoji, str):
        return emoji
    emoji_id = getattr(emoji, "id", None)
    name = getattr(emoji, "name", None)
    if emoji_id is not None and name:
        return f":{name}:"
    return name or str(emoji)


def format_existing_reactions(reactions) -> str:
    items = []
    for reaction in reactions or []:
        count = getattr(reaction, "count", 0) or 0
        if count <= 0:
            continue
        label = format_reaction_emoji(getattr(reaction, "emoji", ""))
        items.append((count, label))
    if not items:
        return "(none)"
    items.sort(key=lambda pair: (-pair[0], pair[1]))
    return ", ".join(f"{label} x{count}" for count, label in items)


def total_reaction_count(reactions) -> int:
    return sum(max(0, getattr(reaction, "count", 0) or 0) for reaction in (reactions or []))


def build_input(message, *, recent_messages=None) -> str:
    sections = []

    if recent_messages:
        target_id = getattr(message, "id", None)
        context_lines = []
        for item in recent_messages:
            item_id = getattr(item, "id", None)
            if target_id is not None and item_id is not None and item_id >= target_id:
                continue
            author = getattr(getattr(item, "author", None), "name", None) or "unknown"
            text = _clean_text(item)
            if not text:
                continue
            context_lines.append(f"{author}: {text}")
        if context_lines:
            sections.append(
                "Recent channel context:\n" + "\n".join(context_lines[-MAX_CONTEXT_MESSAGES:])
            )

    author = getattr(getattr(message, "author", None), "name", None) or "unknown"
    body_parts = []
    text = _clean_text(message)
    if text:
        body_parts.append(text)
    body_parts.extend(_describe_message_extras(message))
    body = " ".join(body_parts) if body_parts else "(empty message)"

    target_block = (
        f"Target Discord message:\n"
        f"{author}: {body}\n"
        f"Existing reactions: {format_existing_reactions(getattr(message, 'reactions', None))}"
    )
    sections.append(target_block)
    return "\n\n".join(sections) + "\n"


def build_questions(emojis: tuple[ReactionEmoji, ...] = REACTION_EMOJIS) -> dict:
    return {
        "react": {
            "type": "noul",
            "instructions": load_reaction_decision(),
        },
        "emoji": {
            "type": "choice",
            "instructions": EMOJI_CHOICE_QUESTION,
            "criteria": {emoji.key: emoji.description for emoji in emojis},
        },
    }


def parse_decision(result, emojis_by_key: dict[str, ReactionEmoji] = EMOJIS_BY_KEY):
    """Parse a Decisions API result into a reaction decision dict, or None if unreadable."""
    answers = _field(result, "answers") or {}
    react = _field(answers, "react")
    probability = _to_finite_float(_field(react, "noul"))
    if probability is None:
        return None
    probability = max(0.0, min(1.0, probability))

    emoji_answer = _field(answers, "emoji")
    emoji_key = str(_field(emoji_answer, "choice") or "").strip()
    if emoji_key not in emojis_by_key:
        emoji_key = ""

    emoji_probability = None
    raw_probs = _field(emoji_answer, "probabilities")
    if emoji_key and isinstance(raw_probs, dict) and emoji_key in raw_probs:
        parsed_prob = _to_finite_float(raw_probs[emoji_key])
        if parsed_prob is not None:
            emoji_probability = max(0.0, min(1.0, parsed_prob))

    return {
        "react": probability >= 0.5,
        "confidence": probability,
        "emoji_key": emoji_key,
        "emoji_probability": emoji_probability,
    }


def _message_age_seconds(message, now_utc: datetime) -> float | None:
    created_at = getattr(message, "created_at", None)
    if not isinstance(created_at, datetime):
        return None
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return max(0.0, (now_utc - created_at).total_seconds())


class ReactionManager:
    def __init__(
        self,
        memory=None,
        *,
        min_reactions: int | None = None,
        min_confidence: float | None = None,
        max_message_age_seconds: float | None = None,
        emojis: tuple[ReactionEmoji, ...] = REACTION_EMOJIS,
        now_utc=None,
    ) -> None:
        self.memory = memory
        self.min_reactions = REACTION_MIN_COUNT if min_reactions is None else min_reactions
        self.min_confidence = REACTION_MIN_CONFIDENCE if min_confidence is None else min_confidence
        self.max_message_age_seconds = (
            REACTION_MAX_MESSAGE_AGE_SECONDS
            if max_message_age_seconds is None
            else max_message_age_seconds
        )
        self.emojis = tuple(emojis)
        self.emojis_by_key = {emoji.key: emoji for emoji in self.emojis}
        self._now_utc = now_utc or (lambda: datetime.now(timezone.utc))
        self._handled: OrderedDict[int, None] = OrderedDict()
        self._in_flight: set[int] = set()

    def _mark_handled(self, message_id: int) -> None:
        self._handled[message_id] = None
        self._handled.move_to_end(message_id)
        while len(self._handled) > MAX_HANDLED_MESSAGES:
            self._handled.popitem(last=False)

    def _get_cached_message(self, client, message_id: int):
        connection = getattr(client, "_connection", None)
        getter = getattr(connection, "_get_message", None)
        if callable(getter):
            return getter(message_id)
        return None

    async def _resolve_message(self, client, payload):
        cached = self._get_cached_message(client, payload.message_id)
        if cached is not None:
            return cached

        channel = client.get_channel(payload.channel_id)
        if channel is None:
            fetch_channel = getattr(client, "fetch_channel", None)
            if callable(fetch_channel):
                try:
                    channel = await fetch_channel(payload.channel_id)
                except discord.HTTPException:
                    return None
        if channel is None or not hasattr(channel, "fetch_message"):
            return None

        try:
            return await channel.fetch_message(payload.message_id)
        except discord.HTTPException:
            return None

    async def handle_raw_reaction_add(self, client, payload) -> bool:
        """Process a raw reaction add event. Returns True if nabemono added a reaction."""
        if self.min_reactions <= 0 or not self.emojis:
            return False

        bot_user = getattr(client, "user", None)
        if bot_user is None:
            return False

        if payload.user_id == bot_user.id:
            return False

        member = getattr(payload, "member", None)
        if member is not None and getattr(member, "bot", False):
            return False

        message_id = payload.message_id
        if message_id in self._handled or message_id in self._in_flight:
            return False

        payload_author_id = getattr(payload, "message_author_id", None)
        if payload_author_id is not None and payload_author_id == bot_user.id:
            self._mark_handled(message_id)
            return False

        message = await self._resolve_message(client, payload)
        if message is None:
            _debug(f"skipped #{message_id} in #{payload.channel_id}: could not fetch message")
            return False

        author = getattr(message, "author", None)
        if author is not None and getattr(author, "id", None) == bot_user.id:
            self._mark_handled(message_id)
            return False

        reactions = getattr(message, "reactions", None) or []
        if any(getattr(reaction, "me", False) for reaction in reactions):
            _debug(f"skipped #{message_id} in #{payload.channel_id}: already reacted")
            self._mark_handled(message_id)
            return False

        total = total_reaction_count(reactions)
        if total < self.min_reactions:
            _debug(
                f"#{message_id} in #{payload.channel_id}: "
                f"{total}/{self.min_reactions} reactions (waiting)"
            )
            return False

        if self.max_message_age_seconds > 0:
            age = _message_age_seconds(message, self._now_utc())
            if age is not None and age > self.max_message_age_seconds:
                _debug(
                    f"skipped #{message_id} in #{payload.channel_id}: "
                    f"message too old ({age:.0f}s > {self.max_message_age_seconds:.0f}s)"
                )
                self._mark_handled(message_id)
                return False

        if message_id in self._handled or message_id in self._in_flight:
            return False

        self._in_flight.add(message_id)
        try:
            recent = (
                self.memory.get_messages(payload.channel_id)
                if self.memory is not None and hasattr(self.memory, "get_messages")
                else None
            )
            prompt_input = build_input(message, recent_messages=recent)
            questions = build_questions(self.emojis)
            try:
                result = await gemini.decide(
                    GEMINI_DECISION_MODEL,
                    prompt_input,
                    questions,
                )
            except Exception as error:
                _log(f"decision error on #{message_id}: {type(error).__name__}: {error}")
                return False

            decision = parse_decision(result, self.emojis_by_key)
            if decision is None:
                _log(f"unreadable decision on #{message_id}: {result!r:.200}")
                return False

            # Mark handled once we have a valid decision so subsequent reactions
            # on the same message don't re-run the decision model.
            self._mark_handled(message_id)

            confidence = decision["confidence"]
            emoji_key = decision["emoji_key"]
            emoji_prob = decision["emoji_probability"]
            prob_note = f", choice p={emoji_prob:.2f}" if emoji_prob is not None else ""

            if confidence < self.min_confidence or not emoji_key:
                _debug(
                    f"denied #{message_id} in #{payload.channel_id} "
                    f"(reactions={total}, p(yes)={confidence:.2f}, "
                    f"threshold={self.min_confidence:.2f}, "
                    f"choice={emoji_key or 'none'}{prob_note})"
                )
                return False

            emoji_spec = self.emojis_by_key[emoji_key]
            try:
                await message.add_reaction(emoji_spec.discord_emoji)
            except discord.HTTPException as error:
                _log(
                    f"failed to add {emoji_spec.key} to #{message_id} "
                    f"in #{payload.channel_id}: {type(error).__name__}: {error}"
                )
                return False

            _log(
                f"reacted {emoji_spec.key} to #{message_id} in #{payload.channel_id} "
                f"(reactions={total}, p(yes)={confidence:.2f}{prob_note})"
            )
            return True
        finally:
            self._in_flight.discard(message_id)
