# Prompt Caching & Watermark Memory

How `nabemono` structures prompts and short-term channel memory to maximize Gemini implicit prefix cache hits.

## Why Prefix Stability Matters

Gemini implicit context caching matches requests strictly from token 0 forward in the order:

```
tools  →  system_instruction  →  contents[0 .. N]
```

Any mutation early in the prefix invalidates everything after it. In this codebase, the static prefix (`tools` + `prompts/system_prompt.txt`) is ~4,650 tokens:

- **16 tool declarations** (`src/response.py`): ~16,609 JSON chars (~4,150 tokens). *(Autonomous `"join"` turns swap to 8 tools / ~1,870 tokens, which uses a separate prefix.)*
- **Static `prompts/system_prompt.txt`**: ~2,063 chars (~515 tokens).

## Design

### 1. Static `system_instruction` + `<turn_context>` Tail

- `prompts/system_prompt.txt` contains **zero dynamic placeholders** so `system_instruction` is byte-identical across turns.
- Per-turn dynamic metadata (`{time}`, `{user}`, `{affection}`, `{autonomy}`, `{target}`) is rendered via `TURN_CONTEXT_TEMPLATE` in `src/prompts.py` and appended as a trailing `<turn_context>...</turn_context>` `user_input` turn at the very end of `contents`.
- `prompts/system_prompt.txt` includes a static notice instructing the model to treat the final `<turn_context>` block as authoritative turn guidance and never mention or quote it.
- `clean_content()` strips `<turn_context>` / `</turn_context>` tags (case-insensitive) from Discord messages to prevent user spoofing.
- `<turn_context>` is never persisted to `StoredMessage.steps_dump`, so it appears only once at the tail of each live request.

### 2. High/Low Watermark Eviction (`MemoryManager`)

Configured in `src/config.py` and instantiated in `src/bot.py`:

- `RESPONSE_HISTORY_MESSAGES = 40` — **low watermark** (surviving messages after compaction)
- `RESPONSE_HISTORY_HIGH_WATERMARK = 100` — **high watermark** (maximum messages before compaction)

Instead of a sliding window (`deque(maxlen=40)`) that evicts `contents[0]` on every new message, `MemoryManager` (`src/short_term_memory.py`) lets channel history grow from `40` up to `100` messages while keeping `contents[0]` pinned. When message #101 arrives, it evicts the oldest 61 messages in one batch back down to `40`, releasing their cached images and file registrations.

### 3. Watermark-Aligned Compaction (`_compact_channel`)

To avoid mid-cycle prefix mutations, cleanup runs **only at watermark eviction** (when `contents[0]` is already shifting):

- **Tool result trimming:** Surviving answered messages older than the latest answered message have `function_result` steps longer than `OLD_TOOL_RESULT_MAX_CHARS` (`500`) replaced with a short omission note via `trim_tool_result()`. The latest answered message keeps its full tool results for follow-ups like `"continue"`.
- **Native image detachment:** Older surviving images beyond `NATIVE_IMAGE_LIMIT` (`4`) are marked `image.inline_detached = True` so `build_prompt()` renders them as text markers (`[imgN: earlier image, not attached]`) rather than inline bytes.
- **Inline payload safety valve:** Because `src/vision.py` sends raw image bytes inline (up to `NATIVE_IMAGE_MAX_BYTES = 5 MB` each) and Gemini caps total inline data at `20 MB`, `MemoryManager` also triggers early `_compact_channel()` if total attached inline image bytes exceed `NATIVE_IMAGE_TOTAL_MAX_BYTES` (`18 MB`).

## Observability

- `src/response.py` reads `usage_metadata.cached_content_token_count` into `ModelTurn.cached_tokens`, accumulates it per turn, and logs `[TOKENS]: INPUT: X (CACHED: Y) OUTPUT: Z`.
- `src/analytics.py` persists `cached_tokens` on `ResponseAnalytics` (defaulting to `0` for legacy JSONL rows).
- `src/bot.py` displays `Input: X (Y cached, Z%)` in `_format_info_message`.
