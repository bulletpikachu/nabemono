"""Unified tools package — imports domain modules to register all built-in tools."""

from __future__ import annotations

from src.tool_registry import registry

# Import domain tool modules in registration order.
import src.tools.reminders  # noqa: F401
import src.tools.canvas  # noqa: F401
import src.tools.discord  # noqa: F401
import src.tools.files  # noqa: F401
from src.tools.web import (  # noqa: F401
    extract_page_text,
    format_page_contents,
    format_search_results,
)
from src.tools.persona import persona_search  # noqa: F401
import src.tools.calc  # noqa: F401
import src.tools.iou  # noqa: F401

# Backwards-compatible alias to the registry's mutable handler map.
available_functions = registry.handlers
execute_tool_call = registry.execute
