from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from typing import Any


ToolHandler = Callable[..., Awaitable[str]]
CommittingCheck = Callable[[dict[str, Any]], bool]


class ToolValidationError(ValueError):
    """Raised when LLM-supplied tool arguments do not match the tool's JSON schema."""


def _default_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}}


def _validate_value(
    tool_name: str,
    key: str,
    value: Any,
    schema: dict[str, Any],
) -> Any:
    if value is None:
        return None

    expected_type = schema.get("type")
    if expected_type == "string":
        if not isinstance(value, str):
            raise ToolValidationError(f"{tool_name}: parameter {key!r} must be a string")
    elif expected_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            else:
                raise ToolValidationError(
                    f"{tool_name}: parameter {key!r} must be an integer"
                )
    elif expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolValidationError(
                f"{tool_name}: parameter {key!r} must be a number"
            )
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            raise ToolValidationError(
                f"{tool_name}: parameter {key!r} must be a boolean"
            )
    elif expected_type == "array":
        if not isinstance(value, list):
            raise ToolValidationError(
                f"{tool_name}: parameter {key!r} must be an array"
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            value = [
                _validate_value(tool_name, f"{key}[{idx}]", item, item_schema)
                for idx, item in enumerate(value)
            ]
    elif expected_type == "object":
        if not isinstance(value, dict):
            raise ToolValidationError(
                f"{tool_name}: parameter {key!r} must be an object"
            )

    enum_values = schema.get("enum")
    if enum_values is not None and value not in enum_values:
        allowed = ", ".join(repr(v) for v in enum_values)
        raise ToolValidationError(
            f"{tool_name}: parameter {key!r} must be one of {allowed} (got {value!r})"
        )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and value < minimum:
            raise ToolValidationError(
                f"{tool_name}: parameter {key!r} must be >= {minimum} (got {value})"
            )
        if maximum is not None and value > maximum:
            raise ToolValidationError(
                f"{tool_name}: parameter {key!r} must be <= {maximum} (got {value})"
            )

    return value


def validate_arguments(spec: ToolSpec, arguments: Any) -> dict[str, Any]:
    """Validate and normalize tool arguments against spec.parameters."""
    if arguments is None:
        args: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        args = dict(arguments)
    else:
        raise ToolValidationError(
            f"{spec.name}: arguments must be a JSON object, got {type(arguments).__name__}"
        )

    params = spec.parameters or {}
    properties = params.get("properties") or {}
    required = params.get("required") or []
    allow_additional = params.get("additionalProperties", False)

    if not allow_additional:
        unknown = [key for key in args if key not in properties]
        if unknown:
            valid = ", ".join(sorted(properties.keys())) or "none"
            raise ToolValidationError(
                f"{spec.name}: unknown parameter(s) {', '.join(repr(k) for k in unknown)}; "
                f"allowed: {valid}"
            )

    missing = [key for key in required if key not in args or args[key] is None]
    if missing:
        raise ToolValidationError(
            f"{spec.name}: missing required parameter(s): {', '.join(missing)}"
        )

    validated: dict[str, Any] = {}
    for key, value in args.items():
        prop_schema = properties.get(key)
        if isinstance(prop_schema, dict):
            validated[key] = _validate_value(spec.name, key, value, prop_schema)
        else:
            validated[key] = value
    return validated


@dataclass(frozen=True)
class ToolSpec:
    """Single source of truth for one LLM-callable tool."""

    name: str
    description: str
    handler: ToolHandler
    parameters: dict[str, Any] = field(default_factory=_default_parameters)
    committing: bool = False
    committing_check: CommittingCheck | None = None
    autonomy_allowed: bool = False
    exclude_in_native_vision: bool = False

    def is_committing_call(self, arguments: dict[str, Any] | None = None) -> bool:
        if self.committing_check is not None:
            return bool(self.committing_check(arguments or {}))
        return self.committing

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_gemini_declaration(self) -> Any:
        from google.genai import types

        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self.parameters,
        )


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
            committing_check=spec.committing_check,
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
        committing_check: CommittingCheck | None = None,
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
                    committing_check=committing_check,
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

    def gemini_declarations(
        self,
        allowed: Collection[str] | None = None,
        *,
        native_vision: bool = False,
    ) -> list[Any]:
        allowed_set = set(allowed) if allowed is not None else None
        return [
            spec.to_gemini_declaration()
            for spec in self._specs.values()
            if not (native_vision and spec.exclude_in_native_vision)
            and (allowed_set is None or spec.name in allowed_set)
        ]

    def committing_names(self) -> frozenset[str]:
        return frozenset(
            spec.name
            for spec in self._specs.values()
            if spec.committing or spec.committing_check is not None
        )

    def is_committing(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> bool:
        spec = self._specs.get(name)
        if spec is None:
            return False
        if arguments is None:
            return bool(spec.committing or spec.committing_check is not None)
        return spec.is_committing_call(arguments)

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
        spec = self._specs.get(tool_call.name)
        raw_args = tool_call.arguments
        validated = validate_arguments(spec, raw_args) if spec is not None else (raw_args or {})
        return await handler(original_message, **validated)


registry = ToolRegistry()
tool = registry.tool
