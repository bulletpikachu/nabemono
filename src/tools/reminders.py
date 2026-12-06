from __future__ import annotations

import json

from src.tool_registry import tool


def _reminders_is_committing(arguments: dict) -> bool:
    return (arguments.get("action") or "").strip().lower() != "list"


@tool(
    description=(
        "Manage the requesting user's personal DM reminders. "
        "Use action='create' to schedule a new reminder (give seconds, at, repeat_seconds, or repeat_time), "
        "action='list' to view active reminders and their ids, "
        "action='edit' to reschedule, snooze (snooze_seconds), rename, or change recurrence of an existing reminder by reminder_id, "
        "or action='cancel' to delete an active reminder by reminder_id. "
        "Timezone defaults to the user's configured Canvas timezone if set, otherwise America/Los_Angeles."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "list", "edit", "cancel"],
                "description": "Operation to perform on the user's reminders",
            },
            "reminder_id": {
                "type": "integer",
                "description": "Required for action='edit' and action='cancel'. Use action='list' first if unknown.",
            },
            "reminder_message": {
                "type": "string",
                "description": "Message text to send when the reminder fires (required for create, optional for edit)",
            },
            "seconds": {
                "type": "integer",
                "minimum": 0,
                "description": "Delay from now in seconds, e.g. 'in 5 minutes' (300). Do not combine with at or snooze_seconds.",
            },
            "snooze_seconds": {
                "type": "integer",
                "minimum": 1,
                "description": "For action='edit': push the reminder back by N seconds from now (or from its scheduled time if still in the future).",
            },
            "at": {
                "type": "string",
                "description": "ISO 8601 datetime, e.g. 2026-09-23T17:00:00. Naive values use timezone. Do not combine with seconds or snooze_seconds.",
            },
            "repeat_seconds": {
                "type": "integer",
                "minimum": 60,
                "description": "Repeat every N seconds after each reminder (minimum 60). Do not combine with repeat_time.",
            },
            "repeat_time": {
                "type": "string",
                "description": "Local 24-hour HH:MM clock time to repeat at, e.g. 09:00. Do not combine with repeat_seconds.",
            },
            "repeat_weekdays": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
                },
                "description": "Days that repeat_time applies to. Omit for every day. Only valid with repeat_time.",
            },
            "clear_repeat": {
                "type": "boolean",
                "description": "For action='edit': set true to turn a recurring reminder into a one-shot reminder.",
            },
            "timezone": {
                "type": "string",
                "description": "IANA timezone for at and repeat_time, e.g. America/New_York.",
            },
        },
        "required": ["action"],
    },
    committing_check=_reminders_is_committing,
)
async def reminders(
    original_message,
    action: str,
    reminder_id: int | None = None,
    reminder_message: str | None = None,
    seconds: int | None = None,
    snooze_seconds: int | None = None,
    at: str | None = None,
    repeat_seconds: int | None = None,
    repeat_time: str | None = None,
    repeat_weekdays=None,
    clear_repeat: bool = False,
    timezone: str | None = None,
) -> str:
    print(f"[TOOL] reminders ({action})")
    from src.reminders import (
        cancel_reminder,
        create_reminder,
        edit_reminder,
        list_reminders,
    )

    if action == "list":
        return json.dumps(list_reminders(original_message), ensure_ascii=False)

    if action == "create":
        if not (reminder_message or "").strip():
            raise ValueError("reminder_message is required when action='create'")
        return json.dumps(
            create_reminder(
                original_message,
                reminder_message,
                seconds=seconds,
                at=at,
                repeat_seconds=repeat_seconds,
                repeat_time=repeat_time,
                repeat_weekdays=repeat_weekdays,
                timezone=timezone,
            ),
            ensure_ascii=False,
        )

    if action == "edit":
        if reminder_id is None:
            raise ValueError("reminder_id is required when action='edit'")
        return json.dumps(
            edit_reminder(
                original_message,
                reminder_id,
                reminder_message=reminder_message,
                seconds=seconds,
                snooze_seconds=snooze_seconds,
                at=at,
                repeat_seconds=repeat_seconds,
                repeat_time=repeat_time,
                repeat_weekdays=repeat_weekdays,
                clear_repeat=clear_repeat,
                timezone=timezone,
            ),
            ensure_ascii=False,
        )

    if action == "cancel":
        if reminder_id is None:
            raise ValueError("reminder_id is required when action='cancel'")
        return json.dumps(
            cancel_reminder(original_message, reminder_id),
            ensure_ascii=False,
        )

    raise ValueError(f"unsupported reminders action: {action!r}")
