from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

import aiohttp

from src.attachments import extract_pdf_text
from src.config import (
    BRAVE_API_KEY,
    BRAVE_MAX_RESULTS,
    BRAVE_TIMEOUT,
    VISIT_PAGE_MAX_BYTES,
    VISIT_PAGE_MAX_CHARS,
    VISIT_PAGE_TIMEOUT,
)
from src.http_client import fetch_public_url, get_http_session
from src.tool_registry import tool

SNIPPET_LIMIT = 300
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
BRAVE_FRESHNESS = {
    "day": "pd",
    "week": "pw",
    "month": "pm",
    "year": "py",
}


def _trim_snippet(content: str | None) -> str:
    text = content or ""
    if len(text) <= SNIPPET_LIMIT:
        return text
    return text[:SNIPPET_LIMIT].rstrip() + "..."


def format_search_results(payload: dict, max_results: int = BRAVE_MAX_RESULTS) -> dict:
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


@tool(
    description="Search the web for current information using Brave Search",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The query to search for",
            },
            "time_range": {
                "type": "string",
                "enum": ["day", "week", "month", "year"],
                "description": "Optional freshness window for search results",
            },
        },
        "required": ["query"],
    },
    autonomy_allowed=True,
)
async def web_search(original_message, query: str, time_range: str | None = None) -> str:
    print("[TOOL] web_search")
    if not BRAVE_API_KEY:
        raise RuntimeError("BRAVE_API_KEY is not configured")

    params: dict[str, object] = {"q": query, "count": BRAVE_MAX_RESULTS}
    if time_range:
        params["freshness"] = BRAVE_FRESHNESS.get(time_range, time_range)

    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": BRAVE_API_KEY,
    }
    timeout = aiohttp.ClientTimeout(total=BRAVE_TIMEOUT)
    session = await get_http_session()
    async with session.get(
        BRAVE_SEARCH_URL,
        headers=headers,
        params=params,
        timeout=timeout,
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

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.chunks: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_endtag(self, tag) -> None:
        if tag in self.SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data) -> None:
        if self._skip_depth:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        else:
            self.chunks.append(text)


def extract_page_text(html: str) -> tuple[str, str]:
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
    url: str,
    title: str,
    content: str,
    content_type: str = "",
    max_chars: int = VISIT_PAGE_MAX_CHARS,
    start_char: int = 0,
) -> dict:
    full_content = content or ""
    total_chars = len(full_content)
    offset = max(0, int(start_char or 0))

    if not full_content:
        summary: dict = {
            "url": url,
            "title": title,
            "content": "",
            "total_chars": 0,
            "note": "no readable text found",
        }
        if content_type:
            summary["content_type"] = content_type
        return summary

    if offset >= total_chars:
        summary = {
            "url": url,
            "title": title,
            "content": "",
            "start_char": offset,
            "total_chars": total_chars,
            "note": f"start_char ({offset}) is past the end of the page ({total_chars} chars)",
        }
        if content_type:
            summary["content_type"] = content_type
        return summary

    end = min(total_chars, offset + max_chars)
    chunk = full_content[offset:end]
    truncated = end < total_chars
    if truncated:
        chunk = chunk.rstrip() + "..."

    summary = {
        "url": url,
        "title": title,
        "content": chunk,
        "total_chars": total_chars,
    }
    if offset > 0:
        summary["start_char"] = offset
    if content_type:
        summary["content_type"] = content_type
    if truncated:
        summary["truncated"] = True
        summary["next_start_char"] = end
    return summary


def _normalize_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("url must be an http or https address")
    return parsed.geturl()


def _page_text_from_body(body: str, content_type: str) -> tuple[str, str]:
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


@tool(
    description=(
        "Visit a public web page or PDF URL and read its text. Use after web_search when a "
        "result's snippet is not enough. If a page is truncated, call again with start_char "
        "set to next_start_char to read further."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The public http or https URL to visit",
            },
            "start_char": {
                "type": "integer",
                "minimum": 0,
                "description": "Optional character offset to continue reading a truncated page (default 0)",
            },
        },
        "required": ["url"],
    },
    autonomy_allowed=True,
)
async def visit_page(original_message, url: str, start_char: int = 0) -> str:
    print("[TOOL] visit_page")
    headers = {
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "application/pdf;q=0.8,text/plain;q=0.8,*/*;q=0.1"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "User-Agent": "Mozilla/5.0 (compatible; nabemono/1.0)",
    }
    final_url, status, reason, resp_headers, charset, raw = await fetch_public_url(
        url,
        headers=headers,
        timeout=VISIT_PAGE_TIMEOUT,
        max_bytes=VISIT_PAGE_MAX_BYTES,
    )
    if status >= 400:
        print(f"[TOOL] visit_page HTTP {status} {final_url}")
        return json.dumps(
            {
                "url": final_url,
                "error": f"HTTP {status}{f' {reason}' if reason else ''}",
                "note": "the page refused or failed the request. try a different URL.",
            },
            ensure_ascii=False,
        )

    content_type = resp_headers.get("Content-Type") or resp_headers.get("content-type") or ""
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type == "application/pdf" or raw.startswith(b"%PDF-"):
        title, content = extract_pdf_text(raw)
    else:
        body = raw.decode(charset or "utf-8", errors="replace")
        title, content = _page_text_from_body(body, content_type)

    return json.dumps(
        format_page_contents(
            final_url,
            title,
            content,
            content_type,
            start_char=start_char,
        ),
        ensure_ascii=False,
    )
