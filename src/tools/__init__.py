"""Unified tools package — imports domain modules to register all built-in tools."""

from __future__ import annotations

import aiohttp  # noqa: F401  # re-exported for test compatibility

from src.tool_registry import ToolValidationError, registry, tool

# Import domain tool modules in registration order.
from src.tools.reminders import reminders  # noqa: F401
from src.tools.canvas import canvas_search, canvas_upcoming  # noqa: F401
from src.tools.discord import (  # noqa: F401
    accessible_channel_ids,
    can_read_channel,
    can_view_channel,
    format_channel_history,
    get_discord_context,
    interim_message,
    read_channel_history,
    resolve_readable_channel,
    search_discord,
)
from src.tools.files import (  # noqa: F401
    SEND_FILE_FORMATS,
    build_docx_file,
    build_text_file,
    read_attachment,
    send_file,
)
from src.tools.web import (  # noqa: F401
    BRAVE_API_KEY,
    extract_page_text,
    format_page_contents,
    format_search_results,
    visit_page,
    web_search,
)
from src.tools.vision import inspect_image  # noqa: F401
from src.tools.persona import persona_search  # noqa: F401
from src.tools.calc import calculate, convert_units, evaluate_expression  # noqa: F401
from src.tools.iou import iou_balance, iou_history, iou_propose  # noqa: F401

# Backwards-compatible alias to the registry's mutable handler map.
available_functions = registry.handlers


async def execute_tool_call(original_message, tool_call) -> str:
    return await registry.execute(original_message, tool_call)
