import asyncio
import contextvars
import json
from collections.abc import Set
from types import SimpleNamespace

import aiohttp

from src.config import (
    RESPONSE_API_KEY,
    RESPONSE_API_URL,
    RESPONSE_FALLBACK_MESSAGE,
    RESPONSE_MAX_TOOL_ROUNDS,
    RESPONSE_MODEL,
    RESPONSE_REASONING_EFFORT,
    RESPONSE_TIMEOUT,
    RESPONSE_TOOL_LIMIT_MESSAGE,
)
from src import vision
from src.http_client import get_http_session
from src.message_splitter import split_reply
from src.tool_registry import ToolValidationError
from src.tools import execute_tool_call, registry
from src.prompts import build_prompt, message_to_turn


MAX_TOOL_ROUNDS = RESPONSE_MAX_TOOL_ROUNDS
# One retry for a busy upstream (the bridge answers 503 with Retry-After when
# all of its Vibe slots are taken) or a dropped connection.
RETRY_STATUSES = {429, 503}
RETRY_DEFAULT_SECONDS = 5
RETRY_MAX_SECONDS = 30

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


def _function_result_text(result):
    if isinstance(result, list):
        return "".join(
            block.get("text", "")
            for block in result
            if block.get("type") == "text"
        )
    return result


def _chunk_text(value):
    """Text inside a content chunk's value, which may be a string or nested chunks."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in value
        )
    return ""


def _reply_text(content):
    """A reply's text. Mistral sends a list of chunks when the model reasons:
    thinking chunks, then text chunks. Only the text chunks are the reply."""
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return content or ""


def _thought_summaries(message):
    summaries = [
        detail.get("summary")
        for detail in message.get("reasoning_details") or []
        if detail.get("type") == "reasoning.summary" and detail.get("summary")
    ]
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    content = message.get("content")
    chunk_thoughts = [
        text
        for part in (content if isinstance(content, list) else [])
        if isinstance(part, dict) and part.get("type") == "thinking"
        and (text := _chunk_text(part.get("thinking")))
    ]
    return summaries or ([reasoning] if reasoning else []) or chunk_thoughts


def _print_thought_summary(message):
    thoughts = _thought_summaries(message)
    if thoughts:
        print("Thought summary:")
        for thought in thoughts:
            print(thought)
        print()


def _tool_definitions(allowed=None):
    """Tool definitions to offer. allowed, when given, limits them to those names."""
    return registry.definitions(allowed=allowed, native_vision=vision.native_mode())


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


def _content_text(content):
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content or []
        if block.get("type") == "text"
    )


def _user_content(content):
    """A user turn as Chat Completions content: plain text, or text and image parts."""
    if isinstance(content, str):
        return content
    if not any(block.get("type") == "image" for block in content or []):
        return _content_text(content)
    parts = []
    for block in content:
        if block.get("type") == "text":
            parts.append({"type": "text", "text": block.get("text", "")})
        elif block.get("type") == "image":
            parts.append({"type": "image_url", "image_url": {
                "url": f"data:{block.get('mime_type', 'image/png')};base64,{block.get('data', '')}",
            }})
    return parts


def _as_parts(content):
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _merge_user_content(first, second):
    """Two user turns' content as one: joined text, or text and image parts in order."""
    if isinstance(first, str) and isinstance(second, str):
        return f"{first}\n{second}"
    return [*_as_parts(first), {"type": "text", "text": "\n"}, *_as_parts(second)]


def _history_to_messages(history):
    """Convert stored steps to OpenAI Chat Completions messages."""
    messages = []
    pending_tool_calls = []

    def flush_tool_calls():
        if pending_tool_calls:
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": list(pending_tool_calls),
            })
            pending_tool_calls.clear()

    for step in history:
        step_type = step.get("type")
        if step_type == "function_call":
            pending_tool_calls.append({
                "id": step.get("id"),
                "type": "function",
                "function": {
                    "name": step.get("name"),
                    "arguments": json.dumps(step.get("arguments") or {}),
                },
            })
            continue

        flush_tool_calls()
        if step_type == "user_input":
            content = _user_content(step.get("content"))
            if messages and messages[-1].get("role") == "user":
                # Channel messages nabemono didn't answer run together: send them
                # as one transcript-like user turn instead of a run of user turns.
                messages[-1]["content"] = _merge_user_content(messages[-1]["content"], content)
            else:
                messages.append({"role": "user", "content": content})
        elif step_type == "assistant_message":
            messages.append({"role": "assistant", "content": _content_text(step.get("content", ""))})
        elif step_type == "function_result":
            tool_message = {
                "role": "tool",
                "tool_call_id": step.get("call_id"),
                "content": str(_function_result_text(step.get("result", ""))),
            }
            if step.get("name"):
                tool_message["name"] = step["name"]
            messages.append(tool_message)
        elif step.get("role"):
            messages.append(step)

    flush_tool_calls()
    return messages


def _retry_delay(response):
    try:
        delay = float(response.headers.get("Retry-After", RETRY_DEFAULT_SECONDS))
    except (TypeError, ValueError):
        delay = RETRY_DEFAULT_SECONDS
    return max(0.0, min(delay, RETRY_MAX_SECONDS))


async def _request_completion(system_instruction, history, allowed_tools=None):
    """POST one Chat Completions request to Sub2API, retrying once if it is busy."""
    url = f"{RESPONSE_API_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {RESPONSE_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": RESPONSE_MODEL,
        "messages": [
            {"role": "system", "content": system_instruction},
            *_history_to_messages(history),
        ],
        "tools": _tool_definitions(allowed_tools),
    }
    if RESPONSE_REASONING_EFFORT:
        payload["reasoning_effort"] = RESPONSE_REASONING_EFFORT
    timeout = aiohttp.ClientTimeout(total=RESPONSE_TIMEOUT)
    session = await get_http_session()

    for attempt in (1, 2):
        try:
            async with session.post(
                url, headers=headers, json=payload, timeout=timeout
            ) as response:
                if response.status in RETRY_STATUSES and attempt == 1:
                    delay = _retry_delay(response)
                    print(f"[RESPONSE RETRY]: {response.status}, retrying in {delay:.0f}s")
                    await asyncio.sleep(delay)
                    continue
                body = await response.json(content_type=None)
                if response.status >= 400:
                    raise ResponseError(f"HTTP {response.status}: {body}")
                return body
        except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as error:
            if attempt == 1 and not isinstance(error, asyncio.TimeoutError):
                print(f"[RESPONSE RETRY]: {type(error).__name__}, retrying")
                continue
            raise ResponseError(f"{type(error).__name__}: {error}") from error
    raise ResponseError("upstream still busy after retry")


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
        "model": RESPONSE_MODEL,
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
        analytics["total_tokens"] = analytics["input_tokens"] + analytics["output_tokens"]
        return [RESPONSE_FALLBACK_MESSAGE], analytics

    if on_commit:
        on_commit()
    analytics["total_tokens"] = analytics["input_tokens"] + analytics["output_tokens"]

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
    print(f"[MODEL]: {RESPONSE_MODEL}")

    # ------- CALL LLM -------
    all_new_steps = []
    tool_results = analytics["tool_results"]
    interim_messages = analytics["interim_messages"]
    output_text = None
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
            completion = await _request_completion(
                system_instruction, history, allowed_tools=allowed_tools
            )
            usage = completion.get("usage") or {}
            round_input_tokens = int(usage.get("prompt_tokens") or 0)
            round_output_tokens = int(usage.get("completion_tokens") or 0)
            analytics["input_tokens"] += round_input_tokens
            analytics["output_tokens"] += round_output_tokens
            analytics["thought_tokens"] += int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            )
            analytics["model"] = completion.get("model") or analytics["model"]
            print(f"[TOKENS]: INPUT: {round_input_tokens} OUTPUT: {round_output_tokens}")

            if completion.get("error"):
                raise ResponseError(f"completion error: {completion['error']}")
            choices = completion.get("choices") or []
            if not choices:
                raise ResponseError(f"no choices in completion: {completion}")
            response_message = choices[0].get("message") or {}
            _print_thought_summary(response_message)
            analytics["thought_signatures"].extend(_thought_summaries(response_message))
            function_calls = response_message.get("tool_calls") or []

            if not function_calls:
                output_text = _reply_text(response_message.get("content"))
                assistant_step = {
                    "type": "assistant_message",
                    "content": [{"type": "text", "text": output_text}],
                }
                history.append(assistant_step)
                all_new_steps.append(assistant_step)
                break

            parsed_calls = []
            for raw_tool_call in function_calls:
                function = raw_tool_call.get("function") or {}
                raw_args = function.get("arguments")
                parse_error = None
                if raw_args is None or raw_args == "":
                    arguments = {}
                elif isinstance(raw_args, dict):
                    arguments = raw_args
                else:
                    try:
                        decoded = json.loads(raw_args)
                    except (json.JSONDecodeError, TypeError) as err:
                        arguments = {}
                        parse_error = f"malformed JSON in tool arguments: {err}"
                    else:
                        if isinstance(decoded, dict):
                            arguments = decoded
                        else:
                            arguments = {}
                            parse_error = (
                                f"tool arguments must be a JSON object, got {type(decoded).__name__}"
                            )
                tool_call = SimpleNamespace(
                    id=raw_tool_call.get("id"),
                    name=function.get("name"),
                    arguments=arguments,
                    parse_error=parse_error,
                )
                parsed_calls.append(tool_call)
                function_step = {
                    "type": "function_call",
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                }
                history.append(function_step)
                all_new_steps.append(function_step)
                analytics["tool_steps"] += 1

            # Group consecutive non-committing calls to run concurrently via
            # asyncio.gather; run committing calls sequentially with on_commit.
            responses = []
            index = 0
            while index < len(parsed_calls):
                call = parsed_calls[index]
                if not call.parse_error and _is_call_committing(call):
                    if on_commit:
                        on_commit()
                    responses.append(await run_one_tool(call))
                    index += 1
                    continue

                batch = []
                while index < len(parsed_calls):
                    candidate = parsed_calls[index]
                    if not candidate.parse_error and _is_call_committing(candidate):
                        break
                    batch.append(candidate)
                    index += 1
                if len(batch) == 1:
                    responses.append(await run_one_tool(batch[0]))
                else:
                    responses.extend(await asyncio.gather(*(run_one_tool(c) for c in batch)))

            for tool_call, function_response in zip(parsed_calls, responses):
                function_result = {
                    "type": "function_result",
                    "name": tool_call.name,
                    "call_id": tool_call.id,
                    "result": [{"type": "text", "text": str(function_response)}],
                }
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
        raise ResponseError("empty reply")
    return output, all_new_steps
