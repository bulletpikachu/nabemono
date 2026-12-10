from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from src.iou.models import IouError
from src.iou.store import IouStore
from src.message_index import message_index


_USER_MENTION_RE = re.compile(r"^<@!?(\d+)>$")


@dataclass(frozen=True)
class ResolvedUser:
    user_id: int
    label: str
    is_bot: bool = False


def display_label(user: Any) -> str:
    """Return the best human-readable label for a Discord user/member object."""
    if user is None:
        return "unknown"
    for attr in ("display_name", "global_name", "name"):
        value = getattr(user, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    uid = getattr(user, "id", None)
    return f"user {uid}" if uid is not None else "unknown"


def _user_matches_name(user: Any, needle_casefolded: str) -> bool:
    for attr in ("name", "display_name", "global_name", "nick"):
        value = getattr(user, attr, None)
        if isinstance(value, str) and value.casefold() == needle_casefolded:
            return True
    return False


def _find_user_object_in_message(
    original_message: Any,
    user_id: int,
) -> Any:
    author = getattr(original_message, "author", None)
    if author is not None and getattr(author, "id", None) == user_id:
        return author
    for user in getattr(original_message, "mentions", None) or []:
        if getattr(user, "id", None) == user_id:
            return user
    guild = getattr(original_message, "guild", None)
    if guild is not None:
        get_member = getattr(guild, "get_member", None)
        if callable(get_member):
            member = get_member(user_id)
            if member is not None:
                return member
        for member in getattr(guild, "members", None) or []:
            if getattr(member, "id", None) == user_id:
                return member
    return None


def resolve_user_label(
    user_id: int,
    *,
    message: Any = None,
    guild: Any = None,
    store: IouStore | None = None,
) -> str:
    """Best-effort human-readable label for a Discord user_id."""
    uid = int(user_id)
    if message is not None:
        user_obj = _find_user_object_in_message(message, uid)
        if user_obj is not None:
            return display_label(user_obj)
        if guild is None:
            guild = getattr(message, "guild", None)

    if guild is not None:
        get_member = getattr(guild, "get_member", None)
        if callable(get_member):
            member = get_member(uid)
            if member is not None:
                return display_label(member)

    if store is not None:
        cached = store.get_user_label(uid)
        if cached:
            return cached

    guild_id = getattr(guild, "id", None) if guild is not None else None
    indexed = message_index.find_author_name_by_id(uid, guild_id=guild_id)
    if indexed:
        return indexed

    return f"user {uid}"


def resolve_discord_user(
    original_message: Any,
    user_ref: Any,
    *,
    store: IouStore | None = None,
    reject_bot: bool = True,
) -> ResolvedUser:
    """Resolve a user mention, numeric ID, or name into a unique ResolvedUser."""
    if user_ref is None:
        raise IouError("user reference cannot be empty")
    raw = str(user_ref).strip()
    if not raw:
        raise IouError("user reference cannot be empty")

    mention = _USER_MENTION_RE.match(raw)
    explicit_id: int | None = None
    if mention:
        explicit_id = int(mention.group(1))
    elif raw.isdigit():
        explicit_id = int(raw)

    if explicit_id is not None:
        user_obj = _find_user_object_in_message(original_message, explicit_id)
        is_bot = bool(getattr(user_obj, "bot", False)) if user_obj is not None else False
        if reject_bot and is_bot:
            raise IouError("you can't record an IOU with a bot")
        label = (
            display_label(user_obj)
            if user_obj is not None
            else resolve_user_label(explicit_id, message=original_message, store=store)
        )
        return ResolvedUser(user_id=explicit_id, label=label, is_bot=is_bot)

    cleaned = raw.lstrip("@").strip()
    if not cleaned:
        raise IouError("user reference cannot be empty")
    needle = cleaned.casefold()

    mention_matches: dict[int, Any] = {}
    for user in getattr(original_message, "mentions", None) or []:
        uid = getattr(user, "id", None)
        if uid is not None and _user_matches_name(user, needle):
            mention_matches[int(uid)] = user
    if len(mention_matches) == 1:
        uid, user_obj = next(iter(mention_matches.items()))
        is_bot = bool(getattr(user_obj, "bot", False))
        if reject_bot and is_bot:
            raise IouError("you can't record an IOU with a bot")
        return ResolvedUser(user_id=uid, label=display_label(user_obj), is_bot=is_bot)
    if len(mention_matches) > 1:
        raise IouError(
            f"multiple users match {cleaned!r}; please @-mention them directly"
        )

    author = getattr(original_message, "author", None)
    if author is not None and _user_matches_name(author, needle):
        is_bot = bool(getattr(author, "bot", False))
        if reject_bot and is_bot:
            raise IouError("you can't record an IOU with a bot")
        return ResolvedUser(
            user_id=int(author.id),
            label=display_label(author),
            is_bot=is_bot,
        )

    guild = getattr(original_message, "guild", None)
    guild_matches: dict[int, Any] = {}
    if guild is not None:
        for member in getattr(guild, "members", None) or []:
            uid = getattr(member, "id", None)
            if uid is None:
                continue
            if reject_bot and getattr(member, "bot", False):
                continue
            if _user_matches_name(member, needle):
                guild_matches[int(uid)] = member
    if len(guild_matches) == 1:
        uid, member = next(iter(guild_matches.items()))
        is_bot = bool(getattr(member, "bot", False))
        if reject_bot and is_bot:
            raise IouError("you can't record an IOU with a bot")
        return ResolvedUser(user_id=uid, label=display_label(member), is_bot=is_bot)
    if len(guild_matches) > 1:
        raise IouError(
            f"multiple users match {cleaned!r}; please @-mention them directly"
        )

    guild_id = getattr(guild, "id", None) if guild is not None else None
    indexed_matches = message_index.find_author_ids_by_name(cleaned, guild_id=guild_id)
    if len(indexed_matches) == 1:
        uid, label = indexed_matches[0]
        return ResolvedUser(user_id=uid, label=label, is_bot=False)
    if len(indexed_matches) > 1:
        raise IouError(
            f"multiple users match {cleaned!r}; please @-mention them directly"
        )

    raise IouError(
        f"could not find user {cleaned!r}; ask the user to @-mention them"
    )
