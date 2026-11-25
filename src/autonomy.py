"""Autonomous replies: a Gemini decision model decides when nabemono joins in uninvited.

In the configured channels, every non-mention message restarts a quiet-window
timer. Once the channel has been quiet for AUTONOMY_QUIET_SECONDS (or after
AUTONOMY_MAX_WAIT_SECONDS in a channel that never goes quiet), the recent
conversation goes to the decision model, which answers with structured JSON:
whether to respond, how confident it is, why, and which message to answer.
nabemono replies only above the confidence threshold, outside its cooldown,
and only if nobody posted while the decision was being made.
"""

import asyncio
import json
import time

from src import gemini, vision
from src.config import (
    AUTONOMY_CHANNEL_IDS,
    AUTONOMY_COOLDOWN_SECONDS,
    AUTONOMY_MAX_WAIT_SECONDS,
    AUTONOMY_MIN_CONFIDENCE,
    AUTONOMY_QUIET_SECONDS,
    GEMINI_DECISION_MODEL,
)

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "respond": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
        "target_message_id": {"type": "string"},
    },
    "required": ["respond", "confidence", "reason"],
}

DECISION_PROMPT = """You decide whether nabemono, a reserved, brief Discord user who is also an AI, \
should join the conversation below on its own. Nobody @-mentioned it.

Say respond=true only when at least one of these clearly holds:
- someone refers to nabemono by name or plainly talks to it without an @-mention
- someone asks a question to the room that nobody has answered, and nabemono could genuinely help
- someone follows up directly on something nabemono said

Say respond=false, the default, when:
- people are talking among themselves, joking, or making small talk
- the question was already answered, or is aimed at a specific other person
- nabemono spoke last, or recently, and nobody engaged with it
- you are unsure

confidence is how sure you are that a person in nabemono's place would speak up now, from 0 to 1.
target_message_id is the id of the message nabemono should respond to, usually the latest relevant one.
reason is one short sentence.

Conversation, oldest first:
{transcript}"""


def _step_text(step):
    content = step.get("content")
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""


def build_transcript(messages, bot_name="nabemono"):
    """Recent channel messages as lines, with nabemono's replies under the message they answered."""
    lines = []
    for message in messages:
        text = " ".join((message.content or "").split())
        for image in getattr(message, "images", []):
            text += " " + (
                vision.native_placeholder(image, attached=False) if vision.native_mode()
                else vision.image_placeholder(image)
            )
        lines.append(f"[{message.id}] {message.author.name}: {text.strip()}")
        for step in getattr(message, "steps_dump", None) or []:
            if step.get("type") == "assistant_message" and _step_text(step).strip():
                lines.append(f"[reply] {bot_name}: {' '.join(_step_text(step).split())}")
    return "\n".join(lines)


def parse_decision(text):
    """The decision as a dict, or None if the model's reply isn't usable."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("respond"), bool):
        return None
    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        return None
    return {
        "respond": data["respond"],
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": str(data.get("reason") or "")[:300],
        "target_message_id": str(data.get("target_message_id") or "").strip(),
    }


async def decide(messages):
    reply = await gemini.generate_text(
        GEMINI_DECISION_MODEL,
        DECISION_PROMPT.replace("{transcript}", build_transcript(messages)),
        max_output_tokens=256,
        json_schema=DECISION_SCHEMA,
    )
    return parse_decision(reply)


class AutonomyManager:
    def __init__(self, memory, respond, *, channel_ids=None, decide_fn=None, clock=time.monotonic):
        self.memory = memory
        self.respond = respond
        self.channel_ids = set(AUTONOMY_CHANNEL_IDS if channel_ids is None else channel_ids)
        self.decide = decide_fn or decide
        self.clock = clock
        self.paused = False
        self._timers = {}
        self._first_pending = {}
        self._last_spoke = {}
        self._busy = set()

    def enabled_for(self, channel_id):
        return channel_id in self.channel_ids

    def observe(self, message):
        """Call for each human, non-mention message. Restarts the channel's quiet-window timer."""
        channel_id = message.channel.id
        if self.paused or not self.enabled_for(channel_id):
            return
        now = self.clock()
        first = self._first_pending.setdefault(channel_id, now)
        delay = max(0.0, min(AUTONOMY_QUIET_SECONDS, first + AUTONOMY_MAX_WAIT_SECONDS - now))
        timer = self._timers.get(channel_id)
        if timer is not None and not timer.done():
            timer.cancel()
        self._timers[channel_id] = asyncio.create_task(self._wait_then_check(channel_id, delay))

    def note_spoke(self, channel_id):
        """nabemono just replied here (mention or autonomous): start the cooldown, drop pending checks."""
        self._last_spoke[channel_id] = self.clock()
        self._first_pending.pop(channel_id, None)
        timer = self._timers.pop(channel_id, None)
        if timer is not None and not timer.done() and timer is not asyncio.current_task():
            timer.cancel()

    def status(self):
        state = "paused" if self.paused else "on"
        channels = ", ".join(str(c) for c in sorted(self.channel_ids)) or "none"
        return f"autonomy {state}; channels: {channels}"

    async def _wait_then_check(self, channel_id, delay):
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        self._first_pending.pop(channel_id, None)
        await self.check(channel_id)

    async def check(self, channel_id):
        if self.paused or channel_id in self._busy:
            return
        last = self._last_spoke.get(channel_id)
        if last is not None and self.clock() - last < AUTONOMY_COOLDOWN_SECONDS:
            print(f"[AUTONOMY]: channel {channel_id} in cooldown, skipping")
            return
        messages = self.memory.get_messages(channel_id)
        if not messages:
            return
        latest_id = messages[-1].id
        self._busy.add(channel_id)
        try:
            try:
                decision = await self.decide(messages)
            except Exception as error:
                print(f"[AUTONOMY ERROR]: {type(error).__name__}: {error}")
                return
            if decision is None:
                print(f"[AUTONOMY]: channel {channel_id} decision unreadable, staying quiet")
                return
            act = decision["respond"] and decision["confidence"] >= AUTONOMY_MIN_CONFIDENCE
            print(
                f"[AUTONOMY]: channel {channel_id} respond={decision['respond']} "
                f"confidence={decision['confidence']:.2f} act={act} reason={decision['reason']!r}"
            )
            if not act:
                return
            current = self.memory.get_messages(channel_id)
            if not current or current[-1].id != latest_id:
                # Someone posted while deciding; their message restarts the timer.
                print(f"[AUTONOMY]: channel {channel_id} moved on while deciding, skipping")
                return
            target = next(
                (m for m in current if str(m.id) == decision["target_message_id"]), current[-1]
            )
            self.note_spoke(channel_id)
            try:
                await self.respond(target)
            except Exception as error:
                # This runs in a background timer task; log instead of losing the error.
                print(f"[AUTONOMY ERROR]: reply failed: {type(error).__name__}: {error}")
        finally:
            self._busy.discard(channel_id)
