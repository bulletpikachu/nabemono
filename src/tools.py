#test

import asyncio
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlparse

import aiohttp

from src.config import (
    BRAVE_API_KEY,
    BRAVE_MAX_RESULTS,
    BRAVE_TIMEOUT,
    VISIT_PAGE_MAX_BYTES,
    VISIT_PAGE_MAX_CHARS,
    VISIT_PAGE_TIMEOUT,
)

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


async def interim_message(original_message, message):
    print("[TOOL] interim_message")
    text = (message or "").strip()
    if not text:
        raise ValueError("message must not be empty")
    if len(text) > 1900:
        text = text[:1900]

    sent = await original_message.channel.send(text)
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


class _HTMLTextExtractor(HTMLParser):
    SKIP_TAGS = {
        "script",
        "style",
        "noscript",
        "svg",
        "template",
        "iframe",
        "nav",
        "footer",
        "header",
    }
    BLOCK_TAGS = {
        "p",
        "div",
        "br",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "tr",
        "section",
        "article",
        "blockquote",
        "pre",
    }

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts = []
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        else:
            self.chunks.append(text)


def extract_page_text(html):
    parser = _HTMLTextExtractor()
    parser.feed(html or "")
    title = " ".join(parser.title_parts).strip()
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in "".join(parser.chunks).splitlines()
    ]
    content = "\n".join(line for line in lines if line)
    return title, content


def format_page_contents(
    url,
    title,
    content,
    content_type="",
    max_chars=VISIT_PAGE_MAX_CHARS,
):
    content = content or ""
    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars].rstrip() + "..."

    summary = {
        "url": url,
        "title": title,
        "content": content,
    }
    if content_type:
        summary["content_type"] = content_type
    if truncated:
        summary["truncated"] = True
    if not content:
        summary["note"] = "no readable text found"
    return summary


def _normalize_url(url):
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("url must be an http or https address")
    return parsed.geturl()


def _page_text_from_body(body, content_type):
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type in {"text/html", "application/xhtml+xml"} or (
        not media_type and body.lstrip().startswith("<")
    ):
        return extract_page_text(body)
    if media_type.startswith("text/") or media_type in {
        "application/json",
        "application/xml",
        "application/javascript",
    }:
        return "", body.strip()
    return "", ""


async def visit_page(original_message, url):
    print("[TOOL] visit_page")
    url = _normalize_url(url)
    headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.1",
        "Accept-Language": "en-US,en;q=0.9",
        "User-Agent": "Mozilla/5.0 (compatible; nabemono/1.0)",
    }
    timeout = aiohttp.ClientTimeout(total=VISIT_PAGE_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url, headers=headers, allow_redirects=True) as response:
            final_url = str(response.url)
            if response.status >= 400:
                reason = (response.reason or "").strip()
                print(f"[TOOL] visit_page HTTP {response.status} {final_url}")
                return json.dumps(
                    {
                        "url": final_url,
                        "error": f"HTTP {response.status}{f' {reason}' if reason else ''}",
                        "note": "the page refused or failed the request. try a different URL.",
                    },
                    ensure_ascii=False,
                )
            content_type = response.headers.get("Content-Type", "")
            raw = await response.content.read(VISIT_PAGE_MAX_BYTES)
            charset = response.charset or "utf-8"
            body = raw.decode(charset, errors="replace")

    title, content = _page_text_from_body(body, content_type)
    return json.dumps(
        format_page_contents(final_url, title, content, content_type),
        ensure_ascii=False,
    )


async def wikipedia_search(original_message, query):
    print("[TOOL] wikipedia_search")
    from src.wikipedia import search_pages

    return json.dumps(search_pages(query), ensure_ascii=False)


async def wikipedia_page(original_message, title):
    print("[TOOL] wikipedia_page")
    from src.wikipedia import get_page

    return json.dumps(get_page(title), ensure_ascii=False)


async def music_queue(original_message):
    print("[TOOL] music_queue")
    from src.music.tools import music_queue as get_music_queue

    return await get_music_queue(original_message)


async def youtube_search(original_message, query, max_results=5):
    print("[TOOL] youtube_search")
    from src.music.tools import youtube_search as search_youtube

    return await search_youtube(original_message, query, max_results)


async def music_play(original_message, url):
    print("[TOOL] music_play")
    from src.music.tools import music_play as play_music

    return await play_music(original_message, url)


# Map function names to implementations
available_functions = {
    "reminder": reminder,
    "interim_message": interim_message,
    "web_search": web_search,
    "visit_page": visit_page,
    "wikipedia_search": wikipedia_search,
    "wikipedia_page": wikipedia_page,
    "music_queue": music_queue,
    "youtube_search": youtube_search,
    "music_play": music_play,
}

async def execute_tool_call(original_message, tool_call):
    function_to_call = available_functions[tool_call.name]
    return await function_to_call(original_message, **(tool_call.arguments or {}))
