import asyncio
import base64
import contextvars
import json
import time
from collections.abc import Mapping, Set
from dataclasses import dataclass, field

import aiohttp
from google.genai import errors as genai_errors
from google.genai import types

from src import gemini, vision
from src.config import (
    GEMINI_RESPONSE_MODEL,
    GEMINI_THINKING_LEVEL,
    RESPONSE_FALLBACK_MESSAGE,
    RESPONSE_MAX_TOOL_ROUNDS,
    RESPONSE_PRIMARY_COOLDOWN_SECONDS,
    RESPONSE_TIMEOUT,
    RESPONSE_TOOL_LIMIT_MESSAGE,
)
from src.message_splitter import split_reply
from src.prompts import build_prompt, message_to_turn
from src.tool_registry import ToolValidationError
from src.tools import execute_tool_call, registry


MAX_TOOL_ROUNDS = RESPONSE_MAX_TOOL_ROUNDS
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRIES = 2
RETRY_DEFAULT_SECONDS = 2
RETRY_MAX_SECONDS = 30

# Monotonic deadline per API key env name while cooling down after a fallback error.
_key_cooldown_until: dict[str, float] = {}


def reset_key_cooldowns() -> None:
    """Clear any active primary-key fallback cooldowns."""
    _key_cooldown_until.clear()

# Per-turn tracker for sent interim Discord messages so an interrupt cancellation
# can delete them cleanly without making interim_message block interruption.
_active_interim_messages: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "active_interim_messages", default=None
)


def record_interim_message(sent_message) -> None:
    """Record a Discord message sent by interim_message for the active turn."""
    bucket = _active_interim_messages.get()
    if bucket is not None and sent_message is not None:
        bucket.append(sent_message)


class ResponseError(Exception):
    """The response model could not produce a reply."""


@dataclass
class ThoughtPart:
    text: str = ""
    signature: str | None = None


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str | None = None
    thought_signature: str | None = None
    parse_error: str | None = None


@dataclass
class ModelTurn:
    text: str = ""
    text_signature: str | None = None
    thoughts: list[ThoughtPart] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    api_key: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    tool_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = None


class _RegistrySetView(Set):
    """Live read-only Set view backed by a ToolRegistry query."""

    def __init__(self, getter):
        self._getter = getter

    def _snapshot(self):
        return self._getter()

    def __contains__(self, value):
        return value in self._snapshot()

    def __iter__(self):
        return iter(self._snapshot())

    def __len__(self):
        return len(self._snapshot())

    def __repr__(self):
        return repr(self._snapshot())


# Live views derived from the unified tool registry (no stale import-time snapshots).
NATIVE_MODE_EXCLUDED_TOOLS = _RegistrySetView(registry.native_excluded_names)
# Side-effecting or externally visible tools: once one starts, the turn has
# crossed the point of no return and can no longer be cancelled by an interrupt.
COMMITTING_TOOLS = _RegistrySetView(registry.committing_names)
# Tools allowed when joining a conversation uninvited.
AUTONOMY_ALLOWED_TOOLS = _RegistrySetView(registry.default_autonomy_allowed_names)


def _encode_thought_signature(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return value


def _decode_thought_signature(value):
    if not value:
        return None
    if isinstance(value, bytes):
        return value
    return base64.b64decode(value)


def _signature_kwargs(step, key="thought_signature"):
    signature = _decode_thought_signature(step.get(key))
    if signature:
        return {"thought_signature": signature}
    return {}


def _function_result_text(result):
    if isinstance(result, list):
        return "".join(
            block.get("text", "")
            for block in result
            if block.get("type") == "text"
        )
    return result


def _function_result_payload(result):
    text = _function_result_text(result)
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    if parsed is not None:
        return {"result": parsed}
    return {"result": str(text)}


def _thought_text(step):
    summary = step.get("summary")
    if isinstance(summary, list):
        return "".join(
            block.get("text", "")
            for block in summary
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return summary or ""


def _content_text(content):
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content or []
        if block.get("type") == "text"
    )


def _print_thought_summary(thoughts):
    texts = [thought.text for thought in thoughts if thought.text]
    if texts:
        print("Thought summary:")
        for thought in texts:
            print(thought)
        print()


def _tool_declarations(allowed=None):
    """Gemini FunctionDeclarations to offer. allowed, when given, limits them to those names."""
    return registry.gemini_declarations(allowed=allowed, native_vision=vision.native_mode())


def _is_call_committing(tool_call):
    if isinstance(COMMITTING_TOOLS, _RegistrySetView):
        return registry.is_committing(tool_call.name, tool_call.arguments)
    return tool_call.name in COMMITTING_TOOLS


def _tool_error_note(tool_name, error):
    if isinstance(error, ToolValidationError):
        return f"invalid arguments for {tool_name}. check the parameter schema and try again."
    if isinstance(error, PermissionError):
        return "permission denied for this tool call."
    if tool_name in {"web_search", "visit_page"}:
        return "the web request failed. try a different approach or another URL."
    return "the tool failed. check the error and try a different approach or explain the issue."


def _user_parts(content):
    if isinstance(content, str):
        return [types.Part(text=content)]

    parts = []
    for block in content or []:
        if block.get("type") == "text":
            parts.append(types.Part(text=block.get("text", "")))
        elif block.get("type") == "image":
            parts.append(
                types.Part.from_bytes(
                    data=base64.b64decode(block.get("data", "")),
                    mime_type=block.get("mime_type", "image/png"),
                )
            )
    return parts or [types.Part(text="")]


def _is_text_only_part(part):
    return part.text is not None and part.inline_data is None


def _history_to_contents(history) -> list[types.Content]:
    """Convert stored steps to Gemini Content turns, merging adjacent user inputs."""
    contents = []
    pending_user_parts = []
    pending_model_parts = []
    pending_function_responses = []

    def flush_user_parts():
        if pending_user_parts:
            contents.append(types.Content(role="user", parts=list(pending_user_parts)))
            pending_user_parts.clear()

    def flush_model_parts():
        if pending_model_parts:
            contents.append(types.Content(role="model", parts=list(pending_model_parts)))
            pending_model_parts.clear()

    def flush_function_responses():
        if pending_function_responses:
            contents.append(
                types.Content(role="user", parts=list(pending_function_responses))
            )
            pending_function_responses.clear()

    for step in history:
        step_type = step.get("type")
        if step_type == "user_input":
            flush_model_parts()
            flush_function_responses()
            new_parts = _user_parts(step.get("content"))
            if not pending_user_parts:
                pending_user_parts.extend(new_parts)
            else:
                last_part = pending_user_parts[-1]
                first_part = new_parts[0]
                if _is_text_only_part(last_part) and _is_text_only_part(first_part):
                    pending_user_parts[-1] = types.Part(text=f"{last_part.text}\n{first_part.text}")
                    pending_user_parts.extend(new_parts[1:])
                elif not _is_text_only_part(last_part) and _is_text_only_part(first_part):
                    pending_user_parts.append(types.Part(text=f"\n{first_part.text}"))
                    pending_user_parts.extend(new_parts[1:])
                else:
                    pending_user_parts.append(types.Part(text="\n"))
                    pending_user_parts.extend(new_parts)
            continue

        flush_user_parts()

        if step_type == "thought":
            flush_function_responses()
            part_kwargs = {"thought": True}
            text = _thought_text(step)
            if text:
                part_kwargs["text"] = text
            part_kwargs.update(_signature_kwargs(step, "signature"))
            if "text" in part_kwargs or "thought_signature" in part_kwargs:
                pending_model_parts.append(types.Part(**part_kwargs))
            continue

        if step_type == "function_call":
            flush_function_responses()
            function_call_kwargs = {
                "name": step.get("name"),
                "args": step.get("arguments") or {},
            }
            if step.get("id"):
                function_call_kwargs["id"] = step["id"]
            part_kwargs = {"function_call": types.FunctionCall(**function_call_kwargs)}
            part_kwargs.update(_signature_kwargs(step))
            pending_model_parts.append(types.Part(**part_kwargs))
            continue

        if step_type == "assistant_message":
            flush_function_responses()
            text = _content_text(step.get("content", ""))
            sig_kwargs = _signature_kwargs(step)
            if text or sig_kwargs or not pending_model_parts:
                pending_model_parts.append(types.Part(text=text, **sig_kwargs))
            continue

        flush_model_parts()
        if step_type == "function_result":
            function_response_kwargs = {
                "name": step.get("name"),
                "response": _function_result_payload(step.get("result", "")),
            }
            if step.get("call_id"):
                function_response_kwargs["id"] = step["call_id"]
            pending_function_responses.append(
                types.Part(function_response=types.FunctionResponse(**function_response_kwargs))
            )

    flush_user_parts()
    flush_model_parts()
    flush_function_responses()
    return contents


def _thinking_config():
    kwargs = {"include_thoughts": True}
    if GEMINI_THINKING_LEVEL:
        level = getattr(types.ThinkingLevel, GEMINI_THINKING_LEVEL, None)
        if level is None:
            raise ValueError(f"invalid GEMINI_THINKING_LEVEL: {GEMINI_THINKING_LEVEL!r}")
        kwargs["thinking_level"] = level
    return types.ThinkingConfig(**kwargs)


def _generate_config(system_instruction, allowed_tools=None):
    declarations = _tool_declarations(allowed_tools)
    config_kwargs = {
        "system_instruction": system_instruction,
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        "thinking_config": _thinking_config(),
    }
    if declarations:
        config_kwargs["tools"] = [types.Tool(function_declarations=declarations)]
        config_kwargs["tool_config"] = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO,
            )
        )
    return types.GenerateContentConfig(**config_kwargs)


def _parse_response(response, model_name) -> ModelTurn:
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    thought_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
    tool_tokens = int(getattr(usage, "tool_use_prompt_token_count", 0) or 0)
    total_tokens = int(getattr(usage, "total_token_count", 0) or 0)
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens + thought_tokens + tool_tokens

    model = getattr(response, "model_version", None) or model_name
    candidates = getattr(response, "candidates", None) or []
    finish_reason = None
    if candidates:
        raw_reason = getattr(candidates[0], "finish_reason", None)
        raw_value = getattr(raw_reason, "value", raw_reason)
        if raw_value is not None:
            finish_reason = str(raw_value)

    if not candidates or not getattr(candidates[0], "content", None):
        feedback = getattr(response, "prompt_feedback", None)
        details = []
        if feedback:
            details.append(f"prompt_feedback={feedback}")
        if finish_reason:
            details.append(f"finish_reason={finish_reason}")
        suffix = f" ({', '.join(details)})" if details else ""
        raise ResponseError(f"no candidates in Gemini response{suffix}")

    thoughts = []
    tool_calls = []
    text_parts = []
    text_signature = None

    for part in candidates[0].content.parts or []:
        signature = _encode_thought_signature(getattr(part, "thought_signature", None))
        function_call = getattr(part, "function_call", None)
        if getattr(part, "thought", False) and not function_call:
            text = getattr(part, "text", None) or ""
            if text or signature:
                thoughts.append(ThoughtPart(text=text, signature=signature))
            continue
        if function_call:
            raw_args = getattr(function_call, "args", None)
            parse_error = None
            if raw_args is None:
                arguments = {}
            elif isinstance(raw_args, Mapping):
                arguments = dict(raw_args)
            else:
                arguments = {}
                parse_error = (
                    f"tool arguments must be a JSON object, got {type(raw_args).__name__}"
                )
            tool_calls.append(
                ToolCall(
                    id=getattr(function_call, "id", None) or None,
                    name=function_call.name,
                    arguments=arguments,
                    thought_signature=signature,
                    parse_error=parse_error,
                )
            )
            continue
        if isinstance(getattr(part, "text", None), str):
            text_parts.append(part.text)
            if signature:
                text_signature = signature

    return ModelTurn(
        text="".join(text_parts),
        text_signature=text_signature,
        thoughts=thoughts,
        tool_calls=tool_calls,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thought_tokens=thought_tokens,
        tool_tokens=tool_tokens,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
    )


def _retry_delay(error, attempt):
    headers = getattr(getattr(error, "response", None), "headers", None)
    retry_after = None
    if headers is not None:
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after is not None:
        try:
            delay = float(retry_after)
            return max(0.0, min(delay, RETRY_MAX_SECONDS))
        except (TypeError, ValueError):
            pass
    return max(0.0, min(float(RETRY_DEFAULT_SECONDS * attempt), RETRY_MAX_SECONDS))


async def _request_with_client(client, contents, config, *, max_retries) -> ModelTurn:
    """Send one generate_content request with a single client, retrying transient errors."""
    for attempt in range(1, max_retries + 2):
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=GEMINI_RESPONSE_MODEL,
                    contents=contents,
                    config=config,
                ),
                timeout=RESPONSE_TIMEOUT,
            )
            return _parse_response(response, GEMINI_RESPONSE_MODEL)
        except asyncio.TimeoutError as error:
            raise ResponseError("TimeoutError: Gemini request timed out") from error
        except genai_errors.APIError as error:
            code = int(getattr(error, "code", 0) or 0)
            if code in RETRY_STATUSES and attempt <= max_retries:
                delay = _retry_delay(error, attempt)
                print(f"[RESPONSE RETRY]: Gemini API {code}, retrying in {delay:.0f}s")
                await asyncio.sleep(delay)
                continue
            raise ResponseError(f"Gemini API {code}: {error}") from error
        except (aiohttp.ClientConnectionError, ConnectionError, OSError) as error:
            if attempt <= max_retries:
                delay = _retry_delay(error, attempt)
                print(f"[RESPONSE RETRY]: {type(error).__name__}, retrying in {delay:.0f}s")
                await asyncio.sleep(delay)
                continue
            raise ResponseError(f"{type(error).__name__}: {error}") from error
        except ResponseError:
            raise
        except Exception as error:
            raise ResponseError(f"{type(error).__name__}: {error}") from error
    raise ResponseError("Gemini upstream still unavailable after retries")


async def _request_completion(system_instruction, history, allowed_tools=None) -> ModelTurn:
    """Send one generate_content request to Google AI Studio Gemini, falling back across keys."""
    contents = _history_to_contents(history)
    try:
        config = _generate_config(system_instruction, allowed_tools=allowed_tools)
    except ValueError as error:
        raise ResponseError(str(error)) from error

    clients = gemini.response_clients()
    for index, (key_name, client) in enumerate(clients):
        has_fallback = index + 1 < len(clients)
        now = time.monotonic()
        if has_fallback:
            cooldown_until = _key_cooldown_until.get(key_name, 0.0)
            if cooldown_until > now:
                remaining = cooldown_until - now
                next_key_name = clients[index + 1][0]
                print(
                    f"[RESPONSE FALLBACK]: skipping {key_name} "
                    f"(cooldown {remaining:.0f}s remaining), using {next_key_name}"
                )
                continue
            _key_cooldown_until.pop(key_name, None)
        try:
            turn = await _request_with_client(
                client,
                contents,
                config,
                max_retries=0 if has_fallback else MAX_RETRIES,
            )
            turn.api_key = key_name
            return turn
        except ResponseError as error:
            if not has_fallback:
                raise
            next_key_name = clients[index + 1][0]
            cooldown_note = ""
            if RESPONSE_PRIMARY_COOLDOWN_SECONDS > 0:
                _key_cooldown_until[key_name] = time.monotonic() + RESPONSE_PRIMARY_COOLDOWN_SECONDS
                cooldown_note = (
                    f" (cooling down {key_name} for {RESPONSE_PRIMARY_COOLDOWN_SECONDS:.0f}s)"
                )
            print(
                f"[RESPONSE FALLBACK]: {key_name} failed ({error}), retrying with {next_key_name}{cooldown_note}"
            )
    raise ResponseError("No Gemini response client configured")


def _autonomy_kind(autonomous):
    """None for an ordinary reply, else "reply" or "join" (True means "join")."""
    if not autonomous:
        return None
    return "join" if autonomous is True else autonomous


async def _cleanup_interim_messages(sent_messages):
    """Best-effort deletion of interim messages sent during a cancelled attempt."""
    for sent in sent_messages:
        delete = getattr(sent, "delete", None)
        if callable(delete):
            try:
                await delete()
            except Exception as error:
                print(f"[INTERIM CLEANUP]: could not delete interim message: {error}")


async def get_response(
    message,
    affection="neutral",
    memory=None,
    autonomous=False,
    *,
    anchor_message=None,
    exclude_message_ids=None,
    on_commit=None,
):
    """Reply to message. autonomous is the kind of unprompted reply, if any:
    "reply" when someone talked to nabemono without an @-mention (the prompt says
    so; all tools stay available), or "join" (or True) when it joins a
    conversation uninvited (the prompt says so, and only AUTONOMY_ALLOWED_TOOLS
    are offered or allowed to run)."""
    analytics = {
        "model": GEMINI_RESPONSE_MODEL,
        "api_key": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "tool_tokens": 0,
        "total_tokens": 0,
        "tool_steps": 0,
        "thought_signatures": [],
        "tool_results": [],
        "interim_messages": [],
    }
    try:
        output, new_steps = await _run_turn(
            message,
            affection,
            memory,
            analytics,
            autonomous,
            anchor_message=anchor_message,
            exclude_message_ids=exclude_message_ids,
            on_commit=on_commit,
        )
    except Exception as error:
        # Any failure (upstream error, timeout, bad response, prompt build)
        # still gets a reply, and nothing half-finished is stored in memory.
        if on_commit:
            on_commit()
        print(f"[RESPONSE ERROR]: {type(error).__name__}: {error}")
        analytics["error"] = f"{type(error).__name__}: {error}"
        if analytics["total_tokens"] == 0:
            analytics["total_tokens"] = (
                analytics["input_tokens"]
                + analytics["output_tokens"]
                + analytics["thought_tokens"]
                + analytics["tool_tokens"]
            )
        return [RESPONSE_FALLBACK_MESSAGE], analytics

    if on_commit:
        on_commit()
    if analytics["total_tokens"] == 0:
        analytics["total_tokens"] = (
            analytics["input_tokens"]
            + analytics["output_tokens"]
            + analytics["thought_tokens"]
            + analytics["tool_tokens"]
        )

    # ------- ADD TO MEMORY -------
    # Store the turn's user_input and model/tool steps on the anchor message
    # (the latest message folded into this turn). message_to_turn replays the
    # model/tool steps next time and rebuilds the user turn from the message.
    target_anchor = anchor_message or message
    if memory:
        user_turns = []
        for stored_message in memory.get_messages(target_anchor.channel.id):
            if stored_message.id == target_anchor.id:
                user_turns = message_to_turn(stored_message)
                break
        memory.dump_steps(target_anchor, user_turns + new_steps)

    return output, analytics


async def _run_turn(
    message,
    affection,
    memory,
    analytics,
    autonomous=False,
    *,
    anchor_message=None,
    exclude_message_ids=None,
    on_commit=None,
):
    """Run the tool loop. Returns (reply messages, new history steps)."""
    kind = _autonomy_kind(autonomous)
    allowed_tools = set(AUTONOMY_ALLOWED_TOOLS) if kind == "join" else None
    if kind:
        analytics["autonomous"] = kind
    # ------- BUILD PROMPT -------
    prompt_kwargs = {"autonomous": kind}
    if anchor_message is not None:
        prompt_kwargs["anchor_message"] = anchor_message
    if exclude_message_ids is not None:
        prompt_kwargs["exclude_message_ids"] = exclude_message_ids
    system_instruction, prompt_history = await build_prompt(
        message, affection, memory, **prompt_kwargs
    )
    history = list(prompt_history)
    print(f"[MODEL]: {GEMINI_RESPONSE_MODEL}")

    # ------- CALL LLM -------
    all_new_steps = []
    used_keys = []
    tool_results = analytics["tool_results"]
    interim_messages = analytics["interim_messages"]
    output_text = None
    last_finish_reason = None
    sent_interim_objects = []
    interim_token = _active_interim_messages.set(sent_interim_objects)

    async def run_one_tool(tool_call):
        try:
            if tool_call.parse_error:
                raise ToolValidationError(tool_call.parse_error)
            if allowed_tools is not None and tool_call.name not in allowed_tools:
                raise PermissionError(
                    f"{tool_call.name} isn't available when joining a conversation uninvited"
                )
            return await execute_tool_call(message, tool_call)
        except Exception as error:
            print(f"[TOOL ERROR]: {tool_call.name}: {error}")
            return json.dumps(
                {
                    "error": str(error),
                    "tool": tool_call.name,
                    "note": _tool_error_note(tool_call.name, error),
                },
                ensure_ascii=False,
            )

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            turn = await _request_completion(
                system_instruction, history, allowed_tools=allowed_tools
            )
            analytics["input_tokens"] += turn.input_tokens
            analytics["output_tokens"] += turn.output_tokens
            analytics["thought_tokens"] += turn.thought_tokens
            analytics["tool_tokens"] += turn.tool_tokens
            analytics["total_tokens"] += turn.total_tokens
            analytics["model"] = turn.model or analytics["model"]
            if turn.api_key and turn.api_key not in used_keys:
                used_keys.append(turn.api_key)
                analytics["api_key"] = ", ".join(used_keys)
            last_finish_reason = turn.finish_reason
            print(f"[TOKENS]: INPUT: {turn.input_tokens} OUTPUT: {turn.output_tokens}")

            _print_thought_summary(turn.thoughts)
            analytics["thought_signatures"].extend(
                thought.text for thought in turn.thoughts if thought.text
            )

            for thought in turn.thoughts:
                thought_step = {"type": "thought"}
                if thought.text:
                    thought_step["summary"] = [{"type": "text", "text": thought.text}]
                if thought.signature:
                    thought_step["signature"] = thought.signature
                history.append(thought_step)
                all_new_steps.append(thought_step)

            if not turn.tool_calls:
                output_text = turn.text
                assistant_step = {
                    "type": "assistant_message",
                    "content": [{"type": "text", "text": output_text}],
                }
                if turn.text_signature:
                    assistant_step["thought_signature"] = turn.text_signature
                history.append(assistant_step)
                all_new_steps.append(assistant_step)
                break

            for tool_call in turn.tool_calls:
                function_step = {
                    "type": "function_call",
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                }
                if tool_call.id:
                    function_step["id"] = tool_call.id
                if tool_call.thought_signature:
                    function_step["thought_signature"] = tool_call.thought_signature
                history.append(function_step)
                all_new_steps.append(function_step)
                analytics["tool_steps"] += 1

            # Group consecutive non-committing calls to run concurrently via
            # asyncio.gather; run committing calls sequentially with on_commit.
            responses = []
            index = 0
            while index < len(turn.tool_calls):
                call = turn.tool_calls[index]
                if not call.parse_error and _is_call_committing(call):
                    if on_commit:
                        on_commit()
                    responses.append(await run_one_tool(call))
                    index += 1
                    continue

                batch = []
                while index < len(turn.tool_calls):
                    candidate = turn.tool_calls[index]
                    if not candidate.parse_error and _is_call_committing(candidate):
                        break
                    batch.append(candidate)
                    index += 1
                if len(batch) == 1:
                    responses.append(await run_one_tool(batch[0]))
                else:
                    responses.extend(await asyncio.gather(*(run_one_tool(c) for c in batch)))

            for tool_call, function_response in zip(turn.tool_calls, responses):
                function_result = {
                    "type": "function_result",
                    "name": tool_call.name,
                    "result": [{"type": "text", "text": str(function_response)}],
                }
                if tool_call.id:
                    function_result["call_id"] = tool_call.id
                history.append(function_result)
                all_new_steps.append(function_result)
                tool_results.append({
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                    "result": str(function_response),
                })
                if tool_call.name == "interim_message":
                    try:
                        payload = json.loads(function_response)
                    except (json.JSONDecodeError, TypeError):
                        payload = None
                    if isinstance(payload, dict) and payload.get("message_id") is not None:
                        interim_messages.append(payload)
    except asyncio.CancelledError:
        if sent_interim_objects:
            await asyncio.shield(_cleanup_interim_messages(list(sent_interim_objects)))
        raise
    finally:
        _active_interim_messages.reset(interim_token)

    if output_text is None:
        # Out of tool rounds. Every call so far has its result in all_new_steps;
        # closing the turn with the limit message as nabemono's reply keeps the
        # history well formed, and saving it lets "continue" pick up from here.
        print(f"[TOOL LIMIT]: still calling tools after {MAX_TOOL_ROUNDS} rounds")
        analytics["tool_limit_reached"] = True
        all_new_steps.append({
            "type": "assistant_message",
            "content": [{"type": "text", "text": RESPONSE_TOOL_LIMIT_MESSAGE}],
        })
        # Sent verbatim (not through split_reply), within Discord's 2000-character limit.
        return [RESPONSE_TOOL_LIMIT_MESSAGE[:2000]], all_new_steps

    # ------- PARSING -------
    output = split_reply(output_text)
    if not output and not interim_messages:
        raise ResponseError(
            f"empty reply (finish_reason={last_finish_reason})"
            if last_finish_reason
            else "empty reply"
        )
    return output, all_new_steps
