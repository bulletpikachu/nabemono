from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from typing import Any


ToolHandler = Callable[..., Awaitable[str]]


def _default_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}}


@dataclass(frozen=True)
class ToolSpec:
    """Single source of truth for one LLM-callable tool."""

    name: str
    description: str
    handler: ToolHandler
    parameters: dict[str, Any] = field(default_factory=_default_parameters)
    committing: bool = False
    autonomy_allowed: bool = False
    exclude_in_native_vision: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry holding tool schemas, handlers, and policy flags in one place."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        # Mutable mapping kept in sync for dispatch and test monkeypatching.
        self.handlers: dict[str, ToolHandler] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        name = (spec.name or "").strip()
        if not name:
            raise ValueError("tool name must not be empty")
        if name in self._specs:
            raise ValueError(f"tool {name!r} is already registered")
        if not (spec.description or "").strip():
            raise ValueError(f"tool {name!r} must have a non-empty description")
        params = spec.parameters or _default_parameters()
        if not isinstance(params, dict) or params.get("type") != "object":
            raise ValueError(f"tool {name!r} parameters must be a JSON Schema object")

        normalized = ToolSpec(
            name=name,
            description=spec.description.strip(),
            handler=spec.handler,
            parameters=params,
            committing=bool(spec.committing),
            autonomy_allowed=bool(spec.autonomy_allowed),
            exclude_in_native_vision=bool(spec.exclude_in_native_vision),
        )
        self._specs[name] = normalized
        self.handlers[name] = normalized.handler
        return normalized

    def tool(
        self,
        *,
        name: str | None = None,
        description: str,
        parameters: dict[str, Any] | None = None,
        committing: bool = False,
        autonomy_allowed: bool = False,
        exclude_in_native_vision: bool = False,
    ) -> Callable[[ToolHandler], ToolHandler]:
        """Decorator that registers an async tool function alongside its schema and flags."""

        def decorator(func: ToolHandler) -> ToolHandler:
            self.register(
                ToolSpec(
                    name=name or func.__name__,
                    description=description,
                    handler=func,
                    parameters=parameters if parameters is not None else _default_parameters(),
                    committing=committing,
                    autonomy_allowed=autonomy_allowed,
                    exclude_in_native_vision=exclude_in_native_vision,
                )
            )
            return func

        return decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def all(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def names(self) -> list[str]:
        return list(self._specs.keys())

    def definitions(
        self,
        allowed: Collection[str] | None = None,
        *,
        native_vision: bool = False,
    ) -> list[dict[str, Any]]:
        allowed_set = set(allowed) if allowed is not None else None
        return [
            spec.to_openai_schema()
            for spec in self._specs.values()
            if not (native_vision and spec.exclude_in_native_vision)
            and (allowed_set is None or spec.name in allowed_set)
        ]

    def committing_names(self) -> frozenset[str]:
        return frozenset(spec.name for spec in self._specs.values() if spec.committing)

    def is_committing(self, name: str) -> bool:
        spec = self._specs.get(name)
        return bool(spec and spec.committing)

    def default_autonomy_allowed_names(self) -> frozenset[str]:
        return frozenset(
            spec.name for spec in self._specs.values() if spec.autonomy_allowed
        )

    def native_excluded_names(self) -> frozenset[str]:
        return frozenset(
            spec.name
            for spec in self._specs.values()
            if spec.exclude_in_native_vision
        )

    async def execute(self, original_message: Any, tool_call: Any) -> str:
        handler = self.handlers.get(tool_call.name)
        if handler is None:
            raise KeyError(f"unknown tool: {tool_call.name}")
        return await handler(original_message, **(tool_call.arguments or {}))


registry = ToolRegistry()
tool = registry.tool
