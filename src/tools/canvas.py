from __future__ import annotations

import json

from src.tool_registry import tool


@tool(
    description=(
        "List the requesting user's upcoming Canvas assignments and calendar events. "
        "Use this when they ask what is due today, this week, or over the next several days. "
        "Items include a uid and has_description flag; call canvas_search with uid or a query "
        "to inspect full descriptions or filter by course. "
        "The user must connect their private feed with /canvas connect first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 30,
                "description": "Optional number of calendar days to include. Omit to use the user's configured summary window.",
            }
        },
    },
)
async def canvas_upcoming(original_message, days: int | None = None) -> str:
    print("[TOOL] canvas_upcoming")
    from src.canvas.service import canvas_service, upcoming_payload

    result = await canvas_service.upcoming(
        original_message.author.id,
        days=days,
    )
    return json.dumps(upcoming_payload(result), ensure_ascii=False)


@tool(
    description=(
        "Search or inspect details of the requesting user's Canvas assignments and events. "
        "Filter by keyword query, course name, item kind ('assignment' or 'event'), or look up "
        "a specific item by uid from canvas_upcoming to read its full description and link."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Optional case-insensitive keyword to match against title, course, and description",
            },
            "course": {
                "type": "string",
                "description": "Optional course name substring to filter by, e.g. 'CS 101' or 'English'",
            },
            "uid": {
                "type": "string",
                "description": "Optional exact item uid (from canvas_upcoming) to fetch that item's full details",
            },
            "kind": {
                "type": "string",
                "enum": ["assignment", "event"],
                "description": "Optional item type filter",
            },
            "days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 30,
                "description": "Optional look-ahead window in days. Omit to search all cached upcoming items.",
            },
            "include_past": {
                "type": "boolean",
                "description": "Optional: set true to include cached past items if any are stored",
            },
            "include_description": {
                "type": "boolean",
                "description": "Whether to include full event descriptions in results (default true)",
            },
        },
    },
)
async def canvas_search(
    original_message,
    query: str | None = None,
    course: str | None = None,
    uid: str | None = None,
    kind: str | None = None,
    days: int | None = None,
    include_past: bool = False,
    include_description: bool = True,
) -> str:
    print("[TOOL] canvas_search")
    from src.canvas.service import canvas_service, search_payload

    result = await canvas_service.search(
        original_message.author.id,
        query=query,
        course=course,
        uid=uid,
        kind=kind,
        days=days,
        include_past=include_past,
    )
    return json.dumps(
        search_payload(result, include_description=include_description),
        ensure_ascii=False,
    )
