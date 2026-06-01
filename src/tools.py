import json
import asyncio
import requests
import time
import requests

_cache = {}

def cached_get(url, cache_time, headers=None):
    now = time.time()

    if url in _cache:
        data, expires_at = _cache[url]
        if now < expires_at:
            return data

    response = requests.get(url, headers=headers).json()

    _cache[url] = (
        response,
        now + cache_time
    )

    return response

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
    return "Reminder task created!"

async def get_server_stats(message):
    print("[TOOL] get_server_stats")
    return cached_get(
        "https://ch.tetr.io/api/general/stats",
        cache_time=60,
        headers={
            "USER-Agent": "nabemono/1.0"
        }
    )["data"]

async def get_user_tetra_league(message, user):
    print("[TOOL] get_user_tetra_league")
    data = cached_get(
        f"https://ch.tetr.io/api/users/{user}/summaries/league",
        cache_time=300,
        headers={
            "USER-Agent": "nabemono/1.0"
        }
    )["data"]
    data.pop("past", None)
    return data

# Map function names to implementations
available_functions = {
    "reminder": reminder,
    "get_server_stats": get_server_stats,
    "get_user_tetra_league": get_user_tetra_league
}

async def execute_tool_call(original_message, tool_call):
    """Parse and execute a single tool call"""
    function_name = tool_call.function.name
    function_to_call = available_functions[function_name]
    function_args = json.loads(tool_call.function.arguments)
    
    # Call the function with unpacked arguments
    return await function_to_call(original_message, **function_args)