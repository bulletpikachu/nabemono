from __future__ import annotations

import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import discord

from src import attachments as attachment_registry
from src.config import (
    ATTACHMENT_MAX_BYTES,
    ATTACHMENT_MAX_CHARS,
    SEND_FILE_MAX_CHARS,
)
from src.tool_registry import tool


SEND_FILE_FORMATS = frozenset(
    {
        "txt",
        "md",
        "csv",
        "json",
        "docx",
        "py",
        "js",
        "ts",
        "html",
        "css",
        "yaml",
        "sql",
    }
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\s*\d+\.\s+(.*)$")
_HR_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_INLINE_MD_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")


def _sanitize_filename(filename: str, fmt: str) -> str:
    name = Path(str(filename or "file")).name.strip()
    name = re.sub(r"[^\w.\- ]+", "_", name).strip(" ._")
    stem = Path(name).stem.strip() or "file"
    stem = stem[:80]
    return f"{stem}.{fmt}"


def build_text_file(content: str) -> bytes:
    return content.encode("utf-8")


def _add_inline_markdown_runs(paragraph, text: str) -> None:
    pos = 0
    for match in _INLINE_MD_RE.finditer(text):
        if match.start() > pos:
            paragraph.add_run(text[pos : match.start()])
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Courier New"
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)
        pos = match.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def build_docx_file(content: str) -> bytes:
    """Build a .docx document, rendering basic Markdown headings, lists, code, and emphasis."""
    from docx import Document

    document = Document()
    text = (content or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text:
        document.add_paragraph("")
    else:
        in_code_block = False
        code_lines: list[str] = []

        def flush_code() -> None:
            if not code_lines:
                return
            para = document.add_paragraph()
            run = para.add_run("\n".join(code_lines))
            run.font.name = "Courier New"
            code_lines.clear()

        for line in text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("```"):
                if in_code_block:
                    flush_code()
                    in_code_block = False
                else:
                    in_code_block = True
                continue
            if in_code_block:
                code_lines.append(line)
                continue
            if not stripped:
                continue
            if _HR_RE.match(line):
                document.add_paragraph("─" * 40)
                continue

            heading = _HEADING_RE.match(stripped)
            if heading:
                level = min(len(heading.group(1)), 4)
                document.add_heading(heading.group(2).strip(), level=level)
                continue

            bullet = _BULLET_RE.match(line)
            if bullet:
                para = document.add_paragraph(style="List Bullet")
                _add_inline_markdown_runs(para, bullet.group(1).strip())
                continue

            numbered = _NUMBERED_RE.match(line)
            if numbered:
                para = document.add_paragraph(style="List Number")
                _add_inline_markdown_runs(para, numbered.group(1).strip())
                continue

            para = document.add_paragraph()
            _add_inline_markdown_runs(para, line)

        if in_code_block:
            flush_code()

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@tool(
    description=(
        "Create a file (.txt, .md, .csv, .json, .docx, or code file) from text and upload it "
        "to the current Discord channel. For .docx, Markdown headings, lists, bold/italic, "
        "and fenced code blocks are formatted automatically."
    ),
    parameters={
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "The file name to use, without a path. The extension is set from format.",
            },
            "content": {
                "type": "string",
                "description": "The full text to put in the file",
            },
            "format": {
                "type": "string",
                "enum": sorted(SEND_FILE_FORMATS),
                "description": "File format to create",
            },
            "caption": {
                "type": "string",
                "description": "Optional short message to send with the file",
            },
        },
        "required": ["filename", "content", "format"],
    },
    committing=True,
)
async def send_file(
    original_message,
    filename: str,
    content: str,
    format: str = "txt",
    caption: str = "",
) -> str:
    print("[TOOL] send_file")
    channel = getattr(original_message, "channel", None)
    if channel is None or not hasattr(channel, "send"):
        raise ValueError("send_file can only be used in a Discord channel")

    fmt = str(format or "txt").strip().lower().lstrip(".")
    if fmt not in SEND_FILE_FORMATS:
        raise ValueError(f"format must be one of: {', '.join(sorted(SEND_FILE_FORMATS))}")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content must be a non-empty string")
    if len(content) > SEND_FILE_MAX_CHARS:
        raise ValueError(
            f"content exceeds the {SEND_FILE_MAX_CHARS} character limit"
        )

    safe_name = _sanitize_filename(filename, fmt)
    if fmt == "docx":
        payload = build_docx_file(content)
    else:
        payload = build_text_file(content)

    caption_text = (caption or "").strip()
    if len(caption_text) > 1900:
        caption_text = caption_text[:1900]

    send_kwargs = {
        "file": discord.File(io.BytesIO(payload), filename=safe_name),
    }
    if caption_text:
        send_kwargs["content"] = caption_text

    sent = await channel.send(**send_kwargs)
    created_at = sent.created_at or datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)

    return json.dumps(
        {
            "status": "sent",
            "filename": safe_name,
            "format": fmt,
            "bytes": len(payload),
            "message_id": sent.id,
            "channel_id": getattr(channel, "id", None),
            "created_at": created_at.isoformat(),
        },
        ensure_ascii=False,
    )


@tool(
    description=(
        "Read the text contents of a non-image file attached to a recent message in this channel. "
        "Files appear in messages as [fileN: filename (size)]. Supports text/code files, .md, "
        ".csv, .json, .docx, and .pdf. Use start_char to read further if truncated."
    ),
    parameters={
        "type": "object",
        "properties": {
            "file_id": {
                "type": "string",
                "description": "The file's id as shown in the message, such as 'file1'",
            },
            "start_char": {
                "type": "integer",
                "minimum": 0,
                "description": "Optional character offset to continue reading a truncated file (default 0)",
            },
        },
        "required": ["file_id"],
    },
    autonomy_allowed=True,
)
async def read_attachment(
    original_message,
    file_id: str,
    start_char: int = 0,
) -> str:
    print("[TOOL] read_attachment")
    stored = attachment_registry.get_file(file_id)
    channel_id = getattr(getattr(original_message, "channel", None), "id", None)
    if stored is None or stored.channel_id != channel_id:
        return json.dumps(
            {
                "file_id": str(file_id),
                "found": False,
                "note": "No such file in this channel's recent messages. Use an id shown as [fileN: ...].",
            },
            ensure_ascii=False,
        )

    raw_bytes = await stored.read_bytes(max_bytes=ATTACHMENT_MAX_BYTES)
    title, text, unsupported = attachment_registry.extract_attachment_text(
        stored.filename,
        stored.content_type,
        raw_bytes,
    )
    if unsupported:
        return json.dumps(
            {
                "file_id": stored.file_id,
                "filename": stored.filename,
                "content_type": stored.content_type,
                "bytes": len(raw_bytes),
                "found": True,
                "readable": False,
                "note": unsupported,
            },
            ensure_ascii=False,
        )

    total_chars = len(text)
    offset = max(0, int(start_char or 0))
    if not text:
        return json.dumps(
            {
                "file_id": stored.file_id,
                "filename": stored.filename,
                "bytes": len(raw_bytes),
                "found": True,
                "readable": True,
                "content": "",
                "total_chars": 0,
                "note": "no readable text found in attachment",
            },
            ensure_ascii=False,
        )

    if offset >= total_chars:
        return json.dumps(
            {
                "file_id": stored.file_id,
                "filename": stored.filename,
                "found": True,
                "readable": True,
                "start_char": offset,
                "total_chars": total_chars,
                "content": "",
                "note": f"start_char ({offset}) is past the end of the file ({total_chars} chars)",
            },
            ensure_ascii=False,
        )

    end = min(total_chars, offset + ATTACHMENT_MAX_CHARS)
    chunk = text[offset:end]
    truncated = end < total_chars
    if truncated:
        chunk = chunk.rstrip() + "..."

    payload: dict = {
        "file_id": stored.file_id,
        "filename": stored.filename,
        "bytes": len(raw_bytes),
        "found": True,
        "readable": True,
        "content": chunk,
        "total_chars": total_chars,
    }
    if title:
        payload["title"] = title
    if offset > 0:
        payload["start_char"] = offset
    if truncated:
        payload["truncated"] = True
        payload["next_start_char"] = end
    return json.dumps(payload, ensure_ascii=False)
