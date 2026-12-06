"""Channel-scoped registry and text extraction for non-image Discord attachments."""

from __future__ import annotations

import io
import itertools
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

from src.config import ATTACHMENT_MAX_BYTES


TEXT_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".log",
        ".xml",
        ".html",
        ".htm",
        ".css",
        ".sql",
        ".py",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cc",
        ".cs",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".r",
        ".swift",
        ".kt",
        ".tex",
        ".bib",
        ".env",
        ".gitignore",
        ".dockerfile",
    }
)

TEXT_MIME_TYPES = frozenset(
    {
        "application/json",
        "application/ld+json",
        "application/xml",
        "application/javascript",
        "application/x-javascript",
        "application/typescript",
        "application/x-python-code",
        "application/x-sh",
        "application/sql",
        "application/yaml",
        "application/x-yaml",
        "application/toml",
    }
)

_ids = itertools.count(1)
_registry: dict[str, StoredFile] = {}


class StoredFile:
    """Metadata and lazy reader for a non-image Discord attachment in short-term memory."""

    def __init__(
        self,
        attachment_id: Any,
        filename: str,
        content_type: str | None,
        size: int,
        attachment: Any = None,
        *,
        data: bytes | None = None,
    ) -> None:
        self.attachment_id = attachment_id
        self.filename = filename or "attachment"
        self.content_type = (content_type or "").strip()
        self.size = int(size or 0)
        self._attachment = attachment
        self._cached_bytes: bytes | None = data
        self.file_id: str | None = None
        self.channel_id: int | None = None

    async def read_bytes(self, max_bytes: int = ATTACHMENT_MAX_BYTES) -> bytes:
        if self._cached_bytes is not None:
            if len(self._cached_bytes) > max_bytes:
                raise ValueError(
                    f"file {self.filename!r} is too large ({len(self._cached_bytes)} bytes; max {max_bytes})"
                )
            return self._cached_bytes
        if self.size and self.size > max_bytes:
            raise ValueError(
                f"file {self.filename!r} is too large ({self.size} bytes; max {max_bytes})"
            )
        if self._attachment is None or not hasattr(self._attachment, "read"):
            raise ValueError(f"file {self.filename!r} is no longer readable")
        raw = await self._attachment.read()
        if len(raw) > max_bytes:
            raise ValueError(
                f"file {self.filename!r} is too large ({len(raw)} bytes; max {max_bytes})"
            )
        self._cached_bytes = raw
        self.size = len(raw)
        return raw


def register(stored_file: StoredFile, channel_id: int) -> StoredFile:
    stored_file.file_id = f"file{next(_ids)}"
    stored_file.channel_id = channel_id
    _registry[stored_file.file_id] = stored_file
    return stored_file


def unregister(stored_file: StoredFile) -> None:
    file_id = getattr(stored_file, "file_id", None)
    if file_id:
        _registry.pop(file_id, None)


def get_file(file_id: str) -> StoredFile | None:
    return _registry.get(str(file_id or "").strip())


def format_size(size: int) -> str:
    value = int(size or 0)
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.1f} MB"


def file_placeholder(stored_file: StoredFile) -> str:
    file_id = getattr(stored_file, "file_id", None) or "file"
    filename = getattr(stored_file, "filename", None) or "attachment"
    size = getattr(stored_file, "size", 0) or 0
    if size > 0:
        return f"[{file_id}: {filename} ({format_size(size)})]"
    return f"[{file_id}: {filename}]"


def _unescape_pdf_literal(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    escapes = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "\\": "\\", "(": "(", ")": ")"}
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if nxt in "01234567":
                octal = nxt
                j = i + 2
                while j < n and len(octal) < 3 and text[j] in "01234567":
                    octal += text[j]
                    j += 1
                out.append(chr(int(octal, 8)))
                i = j
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_pdf_text_fallback(raw_bytes: bytes) -> tuple[str, str]:
    """Minimal pure-Python fallback for simple uncompressed/FlateDecode PDFs."""
    chunks: list[str] = []
    title = ""
    title_match = re.search(rb"/Title\s*\(([^)]{1,300})\)", raw_bytes)
    if title_match:
        title = _unescape_pdf_literal(title_match.group(1).decode("latin-1", errors="replace")).strip()

    streams: list[bytes] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, re.DOTALL):
        body = match.group(1)
        try:
            streams.append(zlib.decompress(body))
        except zlib.error:
            streams.append(body)
    if not streams:
        streams = [raw_bytes]

    for stream in streams:
        decoded = stream.decode("latin-1", errors="ignore")
        for block in re.findall(r"BT\b(.*?)ET\b", decoded, re.DOTALL):
            parts: list[str] = []
            for lit in re.findall(r"\((?:\\.|[^\\)])*\)", block):
                parts.append(_unescape_pdf_literal(lit[1:-1]))
            line = "".join(parts).strip()
            if line:
                chunks.append(line)

    return title, "\n".join(chunks).strip()


def extract_pdf_text(raw_bytes: bytes) -> tuple[str, str]:
    """Extract (title, text) from PDF bytes using pypdf with a pure-Python fallback."""
    if not raw_bytes:
        return "", ""
    try:
        from pypdf import PdfReader
    except ImportError:
        return _extract_pdf_text_fallback(raw_bytes)

    reader = PdfReader(io.BytesIO(raw_bytes))
    title = ""
    metadata = getattr(reader, "metadata", None)
    if metadata is not None:
        raw_title = getattr(metadata, "title", None)
        if isinstance(raw_title, str):
            title = raw_title.strip()
    pages: list[str] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return title, "\n\n".join(pages).strip()


def extract_docx_text(raw_bytes: bytes) -> str:
    """Extract readable text from .docx bytes (paragraphs and tables)."""
    try:
        from docx import Document
    except ImportError:
        return _extract_docx_text_xml(raw_bytes)

    document = Document(io.BytesIO(raw_bytes))
    lines: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            lines.append(para.text)
    for table in document.tables:
        for row in table.rows:
            cells = [" ".join(cell.text.split()) for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    return "\n".join(lines).strip()


def _extract_docx_text_xml(raw_bytes: bytes) -> str:
    """Pure-Python fallback reading word/document.xml directly from a .docx zip."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
        xml_bytes = archive.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines: list[str] = []
    for para in root.iter(f"{ns}p"):
        texts = [node.text for node in para.iter(f"{ns}t") if node.text]
        line = "".join(texts).strip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def extract_attachment_text(
    filename: str,
    content_type: str,
    raw_bytes: bytes,
) -> tuple[str, str, str | None]:
    """Extract (title, text, unsupported_reason) from attachment bytes."""
    ext = Path(filename or "").suffix.lower()
    media_type = (content_type or "").split(";", 1)[0].strip().lower()

    if media_type == "application/pdf" or ext == ".pdf" or raw_bytes.startswith(b"%PDF-"):
        title, text = extract_pdf_text(raw_bytes)
        return title, text, None

    if (
        ext == ".docx"
        or media_type
        == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ):
        text = extract_docx_text(raw_bytes)
        return "", text, None

    is_text = (
        media_type.startswith("text/")
        or media_type in TEXT_MIME_TYPES
        or ext in TEXT_EXTENSIONS
    )
    if is_text:
        if b"\x00" in raw_bytes[:4096]:
            return "", "", f"binary file ({ext or media_type or 'unknown'}) cannot be read as text"
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        return "", text, None

    return (
        "",
        "",
        f"unsupported file type ({media_type or ext or 'binary'}); supported: text/code files, .md, .csv, .json, .docx, .pdf",
    )
