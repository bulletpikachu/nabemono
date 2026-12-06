from __future__ import annotations

import asyncio
import json

from src.tool_registry import tool


@tool(
    description=(
        "Search authoritative facts about your own biography, preferences, history, and identity. "
        "Always use this before answering a personal question about yourself."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A short description of the personal information to search for, such as 'favorite color' or 'age'",
            }
        },
        "required": ["query"],
    },
    autonomy_allowed=True,
)
async def persona_search(original_message, query: str) -> str:
    print("[TOOL] persona_search")
    from src.persona.service import persona_store

    matches = await asyncio.to_thread(persona_store.search, query)
    return json.dumps(
        {
            "query": str(query or "").strip(),
            "found": bool(matches),
            "matches": [
                {
                    "key": fact.key,
                    "value": fact.value,
                    "match": fact.match,
                }
                for fact in matches
            ],
            "note": (
                "These facts are authoritative."
                if matches
                else "No matching persona fact exists. Do not invent an answer."
            ),
        },
        ensure_ascii=False,
    )
