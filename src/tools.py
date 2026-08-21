import asyncio
import json

import aiohttp

from src.config import BRAVE_API_KEY, BRAVE_MAX_RESULTS, BRAVE_TIMEOUT

SNIPPET_LIMIT = 300
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
BRAVE_FRESHNESS = {
    "day": "pd",
    "week": "pw",
    "month": "pm",
    "year": "py",
}


async def reminder_task(channel, user, seconds, reminder_message):
    await asyncio.sleep(seconds)

    await channel.send(
        f"<@{user.id}> {reminder_message}"
    )

async def reminder(original_message, seconds, reminder_message):
    print("[TOOL] reminder")
    asyncio.create_task(
            reminder_task(
                original_message.channel,
                original_message.author,
                seconds,
                reminder_message
            )
        )
    return f"Reminder task created for {original_message.author.name} in {seconds} seconds with message: '{reminder_message}'"


def _trim_snippet(content):
    content = content or ""
    if len(content) <= SNIPPET_LIMIT:
        return content
    return content[:SNIPPET_LIMIT].rstrip() + "..."


def format_search_results(payload, max_results=BRAVE_MAX_RESULTS):
    web_results = (payload.get("web") or {}).get("results") or []
    query = payload.get("query") or {}
    summary = {
        "query": query.get("original", ""),
        "results": [
            {
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "content": _trim_snippet(result.get("description", "")),
            }
            for result in web_results[:max_results]
        ],
    }

    if not summary["results"]:
        summary["note"] = "no results returned"

    return summary


async def web_search(original_message, query, time_range=None):
    print("[TOOL] web_search")
    if not BRAVE_API_KEY:
        raise RuntimeError("BRAVE_API_KEY is not configured")

    params = {"q": query, "count": BRAVE_MAX_RESULTS}
    if time_range:
        params["freshness"] = BRAVE_FRESHNESS.get(time_range, time_range)

    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": BRAVE_API_KEY,
    }
    timeout = aiohttp.ClientTimeout(total=BRAVE_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(
            BRAVE_SEARCH_URL,
            headers=headers,
            params=params,
        ) as response:
            response.raise_for_status()
            payload = await response.json(content_type=None)

    return json.dumps(format_search_results(payload), ensure_ascii=False)



# Map function names to implementations
available_functions = {
    "reminder": reminder,
    "web_search": web_search,
}

async def execute_tool_call(original_message, tool_call):
    function_to_call = available_functions[tool_call.name]
    return await function_to_call(original_message, **(tool_call.arguments or {}))
