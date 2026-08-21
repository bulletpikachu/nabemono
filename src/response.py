import re
import json
from types import SimpleNamespace

import aiohttp

from src.config import OPENROUTER_API_KEY, RESPONSE_MODEL
from src.tools import execute_tool_call
from src.prompts import build_prompt, message_to_turn


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

with open("src/tools.json", "r", encoding="utf-8") as f:
    tools = json.load(f)

MAX_TOOL_ROUNDS = 8


def _parse_output_text(text):
    buffer = text.strip()
    if not buffer:
        return []

    sentences = re.split(r'(?<=[.!?])\s+|\n+', buffer)
    output = []
    remaining = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if sentence.rstrip().endswith(".."):
            remaining += sentence + " "
            continue

        full_sentence = (remaining + sentence).strip()
        remaining = ""
        if full_sentence:
            output.append(full_sentence.rstrip("."))

    if remaining.strip():
        output.append(remaining.strip().rstrip("."))

    return output


def _sanitize_step(step):
    """Drop empty text blocks from a step dump.

    The model emits thought steps whose summary is an empty text block. Replaying
    one is rejected with "Missing text in content of type text", so strip them
    while keeping the thought signature that carries tool context.
    """
    sanitized = dict(step)
    for field in ("content", "summary", "result"):
        blocks = sanitized.get(field)
        if not isinstance(blocks, list):
            continue

        kept = [
            block
            for block in blocks
            if not (
                isinstance(block, dict)
                and block.get("type") == "text"
                and not block.get("text")
            )
        ]
        if kept:
            sanitized[field] = kept
        else:
            sanitized.pop(field, None)

    return sanitized


def _thought_summaries(message):
    summaries = [
        detail.get("summary")
        for detail in message.get("reasoning_details") or []
        if detail.get("type") == "reasoning.summary" and detail.get("summary")
    ]
    reasoning = message.get("reasoning")
    return summaries or ([reasoning] if reasoning else [])


def _print_thought_summary(message):
    thoughts = _thought_summaries(message)
    if thoughts:
        print("Thought summary:")
        for thought in thoughts:
            print(thought)
        print()


def _openrouter_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object"}),
            },
        }
        for tool in tools
    ]


def _content_to_openrouter(content):
    if isinstance(content, str):
        return content

    converted = []
    for block in content or []:
        if block.get("type") == "text":
            converted.append({"type": "text", "text": block.get("text", "")})
        elif block.get("type") == "image":
            converted.append({
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{block.get('mime_type', 'image/jpeg')};base64,"
                        f"{block.get('data', '')}"
                    ),
                },
            })
    return converted


def _history_to_openrouter(history):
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
            arguments = step.get("arguments") or {}
            pending_tool_calls.append({
                "id": step.get("id"),
                "type": "function",
                "function": {
                    "name": step.get("name"),
                    "arguments": json.dumps(arguments),
                },
            })
            continue

        flush_tool_calls()
        if step_type == "user_input":
            messages.append({
                "role": "user",
                "content": _content_to_openrouter(step.get("content")),
            })
        elif step_type == "assistant_message":
            content = step.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    block.get("text", "")
                    for block in content
                    if block.get("type") == "text"
                )
            messages.append({"role": "assistant", "content": content})
        elif step_type == "function_result":
            result = step.get("result", "")
            if isinstance(result, list):
                result = "".join(
                    block.get("text", "")
                    for block in result
                    if block.get("type") == "text"
                )
            messages.append({
                "role": "tool",
                "tool_call_id": step.get("call_id"),
                "content": str(result),
            })
        elif step.get("role"):
            messages.append(step)

    flush_tool_calls()
    return messages


async def _request_completion(system_instruction, history):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": RESPONSE_MODEL,
        "messages": [
            {"role": "system", "content": system_instruction},
            *_history_to_openrouter(history),
        ],
        "tools": _openrouter_tools(),
        "reasoning": {
            "enabled": True,
            "exclude": False,
        },
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
        ) as response:
            response.raise_for_status()
            return await response.json(content_type=None)


async def get_response(message, affection="neutral", memory=None, long_term_memories=None):
    
    # ------- BUILD PROMPT -------
    prompt = await build_prompt(
        message,
        affection,
        memory,
        long_term_memories=long_term_memories,
    )
    history = list(prompt[1])

    # ------- CALL LLM -------
    all_new_steps = []
    tool_steps = 0
    input_tokens = 0
    output_tokens = 0
    thought_tokens = 0
    tool_tokens = 0
    thought_signatures = []
    tool_results = []
    completion = None
    output_text = ""

    for _ in range(MAX_TOOL_ROUNDS):
        completion = await _request_completion(prompt[0], history)
        usage = completion.get("usage") or {}
        round_input_tokens = int(usage.get("prompt_tokens") or 0)
        round_output_tokens = int(usage.get("completion_tokens") or 0)
        input_tokens += round_input_tokens
        output_tokens += round_output_tokens
        thought_tokens += int(
            (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0
            ) or 0
        )
        print(
            f"[TOKENS]: INPUT: {round_input_tokens} "
            f"OUTPUT: {round_output_tokens}"
        )

        choices = completion.get("choices") or []
        response_message = choices[0].get("message", {}) if choices else {}
        _print_thought_summary(response_message)
        thought_signatures.extend(_thought_summaries(response_message))
        output_text = response_message.get("content") or ""
        function_calls = response_message.get("tool_calls") or []

        if not function_calls:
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
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_call = SimpleNamespace(
                id=raw_tool_call.get("id"),
                name=function.get("name"),
                arguments=arguments,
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
            tool_steps += 1

        for tool_call in parsed_calls:
            try:
                function_response = await execute_tool_call(message, tool_call)
            except Exception as error:
                function_response = f"Error executing {tool_call.name}: {error}"
                print(f"[TOOL ERROR]: {tool_call.name}: {error}")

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

    # ------- PARSING -------
    output = _parse_output_text(output_text)

    # ------- ADD TO MEMORY -------
    # Store a complete turn replacement: user_input + model/tool steps so
    # message_to_turn can replay the full Interaction history next time.
    if memory:
        user_turns = []
        for stored_message in memory.get_messages(message.channel.id):
            if stored_message.id == message.id:
                user_turns = message_to_turn(stored_message)
                break
        memory.dump_steps(message, user_turns + all_new_steps)

    analytics = {
        "model": (
            completion.get("model", RESPONSE_MODEL)
            if completion
            else RESPONSE_MODEL
        ),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": thought_tokens,
        "tool_tokens": tool_tokens,
        "total_tokens": input_tokens + output_tokens,
        "tool_steps": tool_steps,
        "thought_signatures": thought_signatures,
        "tool_results": tool_results,
    }

    return output, analytics
