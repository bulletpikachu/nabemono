"""Autonomous replies: Gemini decision models decide when nabemono speaks unprompted.

In nabemono's channels (CHANNEL_ID, comma-separated), two decisions can follow a message that
doesn't mention nabemono, each with its own confidence:

- the reply check (prompts/autonomy_reply_check.txt): is someone talking
  directly to nabemono, and does their message warrant a reply? It runs
  immediately, but only on the AUTONOMY_REPLY_FOLLOWUP_MESSAGES messages after
  nabemono sends a message in the channel.
- the join check (prompts/autonomy_decision.txt): should nabemono join a
  conversation it isn't part of? Every message restarts its quiet-window timer,
  and it runs once the channel has been quiet for AUTONOMY_QUIET_SECONDS (or
  after AUTONOMY_MAX_WAIT_SECONDS in a channel that never goes quiet). Skipped
  when the reply check already replied in this window.

Each check is one request to the Gemini Decisions API (GEMINI_DECISION_MODEL,
gemini-decision-1): a yes/no question whose calibrated probability is the
confidence, and a choice question for which message to answer. The check's
prompt file is the yes/no question. nabemono replies only above that check's
confidence threshold, only if nobody posted while it was deciding, and not in a window
during which it answered an @-mention.
"""

import asyncio
from datetime import datetime, timezone
import math
import time

from src import gemini, vision
from src.analytics import AutonomyDecisionRecord
from src.prompts import load_autonomy_decision, load_autonomy_reply_check
from src.config import (
    AUTONOMY_LOG,
    AUTONOMY_MAX_WAIT_SECONDS,
    AUTONOMY_MIN_CONFIDENCE,
    AUTONOMY_QUIET_SECONDS,
    AUTONOMY_REPLY_FOLLOWUP_MESSAGES,
    AUTONOMY_REPLY_MIN_CONFIDENCE,
    CHANNEL_IDS,
    GEMINI_DECISION_MODEL,
)

REPLY, JOIN = "reply", "join"
BUSY_POLL_SECONDS = 0.2
CHECK_NAMES = {REPLY: "reply check", JOIN: "join check"}
BOT_NAME = "nabemono"


def _min_confidence(kind):
    return AUTONOMY_REPLY_MIN_CONFIDENCE if kind == REPLY else AUTONOMY_MIN_CONFIDENCE


def _load_prompt(kind):
    return load_autonomy_reply_check() if kind == REPLY else load_autonomy_decision()

# Detailed logging: every observed message and every decision with its
# confidence. Off by default; on with --log-autonomy or AUTONOMY_LOG=1.
_verbose = AUTONOMY_LOG


def set_verbose(enabled):
    global _verbose
    _verbose = bool(enabled)


def verbose():
    return _verbose


def _log(text):
    """Always printed: replies nabemono decided to make, and errors."""
    print(f"[AUTONOMY]: {text}")


def _debug(text):
    """Printed only in detailed logging mode."""
    if _verbose:
        print(f"[AUTONOMY]: {text}")


def _preview(text, limit=60):
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# The choice question for which message to answer; its options are the message ids.
TARGET_QUESTION = (
    "Which message in the Discord conversation above should nabemono respond to? "
    "Each option is a message id, the number in brackets at the start of a line. "
    "Pick the message that most calls for nabemono's response, usually the latest relevant one."
)
# Gemini allows at most 255 options per choice question.
MAX_TARGET_OPTIONS = 255


def _step_text(step):
    content = step.get("content")
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""


def build_transcript(messages, bot_name=BOT_NAME, replying_to_bot=frozenset()):
    """Recent channel messages as lines, with nabemono's replies under the message they answered.
    Messages whose ids are in replying_to_bot are marked as Discord replies to nabemono."""
    lines = []
    for message in messages:
        text = " ".join((message.content or "").split())
        for image in getattr(message, "images", []):
            text += " " + (
                vision.native_placeholder(image, attached=False) if vision.native_mode()
                else vision.image_placeholder(image)
            )
        marker = f" (replying to {bot_name})" if message.id in replying_to_bot else ""
        lines.append(f"[{message.id}] {message.author.name}{marker}: {text.strip()}")
        for step in getattr(message, "steps_dump", None) or []:
            if step.get("type") == "assistant_message" and _step_text(step).strip():
                lines.append(f"[reply] {bot_name}: {' '.join(_step_text(step).split())}")
    return "\n".join(lines)


def _field(obj, name):
    """A field of an SDK response object or of a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def parse_decision(result):
    """The Decisions API result as a decision dict, or None if it isn't usable."""
    answers = _field(result, "answers") or {}
    respond = _field(answers, "respond")
    try:
        probability = float(_field(respond, "noul"))
    except (TypeError, ValueError):
        return None
    probability = max(0.0, min(1.0, probability))
    target = _field(answers, "target")
    target_id = str(_field(target, "choice") or "").strip()
    reason = f"p(yes)={probability:.2f}"
    if target_id:
        try:
            target_probability = float((_field(target, "probabilities") or {}).get(target_id))
            reason += f", target p={target_probability:.2f}"
        except (TypeError, ValueError):
            pass
    return {
        "respond": probability >= 0.5,
        "confidence": probability,
        "reason": reason,
        "target_message_id": target_id,
    }


def build_questions(messages, kind=JOIN):
    questions = {"respond": {"type": "noul", "instructions": _load_prompt(kind)}}
    ids = list(dict.fromkeys(str(message.id) for message in messages))[-MAX_TARGET_OPTIONS:]
    if len(ids) >= 2:
        # A choice needs at least two options; with one message the target is the latest anyway.
        questions["target"] = {"type": "choice", "instructions": TARGET_QUESTION, "criteria": {id: "" for id in ids}}
    return questions


def _parse_target_probabilities(result) -> dict[str, float]:
    answers = _field(result, "answers") or {}
    target = _field(answers, "target")
    raw_probs = _field(target, "probabilities")
    if not isinstance(raw_probs, dict):
        return {}
    parsed = {}
    for key, raw_prob in raw_probs.items():
        if isinstance(raw_prob, bool):
            continue
        try:
            prob = float(raw_prob)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(prob):
            continue
        parsed[str(key)] = max(0.0, min(1.0, prob))
    return parsed


async def decide(messages, kind=JOIN, replying_to_bot=frozenset()):
    transcript = build_transcript(messages, replying_to_bot=replying_to_bot)
    result = await gemini.decide(
        GEMINI_DECISION_MODEL,
        f"Discord conversation, oldest first:\n{transcript}\n",
        build_questions(messages, kind),
    )
    decision = parse_decision(result)
    if decision is not None:
        target_probs = _parse_target_probabilities(result)
        if target_probs:
            decision["target_probabilities"] = target_probs
    return decision


class AutonomyManager:
    def __init__(
        self,
        memory,
        respond,
        *,
        channel_ids=None,
        decide_fn=None,
        clock=time.monotonic,
        on_decision=None,
    ):
        """respond(target, kind) sends the reply; kind is "reply" or "join"."""
        self.memory = memory
        self.respond = respond
        # Autonomy runs in nabemono's channels, CHANNEL_ID (comma-separated).
        default = CHANNEL_IDS
        self.channel_ids = set(default if channel_ids is None else channel_ids)
        self.decide = decide_fn or decide
        self.clock = clock
        self._on_decision = on_decision
        self.paused = False
        self._timers = {}          # channel -> {kind: task}
        self._first_pending = {}   # channel -> when the current window started
        self._replying_to_bot = {} # channel -> ids of Discord replies to nabemono
        # Mention replies: channels with one in progress, and when the last one
        # started or finished. A window during which nabemono answered a mention
        # gets no autonomous reply.
        self._mention_active = set()
        self._mention_at = {}
        # channel -> how many more messages get an immediate reply check
        self._followups_left = {}
        self._busy = set()

    def enabled_for(self, channel_id):
        return channel_id in self.channel_ids

    def observe(self, message, replying_to_bot=False):
        """Call for each human, non-mention message. Restarts the join check's quiet-window
        timer, and right after nabemono spoke, runs the reply check on this message now.
        replying_to_bot: the message is a Discord reply to one of nabemono's messages."""
        channel_id = message.channel.id
        if self.paused or not self.enabled_for(channel_id):
            return
        if replying_to_bot:
            ids = self._replying_to_bot.setdefault(channel_id, [])
            ids.append(message.id)
            del ids[:-50]
        # Soon after nabemono spoke, check each message for a reply right away.
        followup = self._followups_left.get(channel_id, 0) > 0
        if followup:
            self._followups_left[channel_id] -= 1
        now = self.clock()
        first = self._first_pending.setdefault(channel_id, now)
        self._cancel_timers(channel_id)
        timers = self._timers.setdefault(channel_id, {})
        join_delay = max(0.0, min(AUTONOMY_QUIET_SECONDS, first + AUTONOMY_MAX_WAIT_SECONDS - now))
        timers[JOIN] = asyncio.create_task(self._wait_then_check(channel_id, JOIN, join_delay, first))
        if followup:
            timers[REPLY] = asyncio.create_task(self._wait_then_check(channel_id, REPLY, 0.0, first))
            used = AUTONOMY_REPLY_FOLLOWUP_MESSAGES - self._followups_left[channel_id]
            when = f"reply check now (follow-up {used}/{AUTONOMY_REPLY_FOLLOWUP_MESSAGES}), "
        else:
            when = ""
        _debug(
            f"channel {channel_id}: message {message.id} from {message.author.name} "
            f"{_preview(message.content)!r}; {when}join check in {join_delay:.0f}s if it stays quiet"
        )

    def _cancel_timers(self, channel_id, keep=None):
        """Cancel the channel's pending checks (all but keep) and forget them."""
        for task in self._timers.pop(channel_id, {}).values():
            if task is not keep and not task.done():
                task.cancel()

    def _end_window(self, channel_id, keep=None):
        self._cancel_timers(channel_id, keep=keep)
        self._first_pending.pop(channel_id, None)

    def mention_reply_started(self, channel_id):
        """nabemono is answering a mention here: skip the current window."""
        if not self.enabled_for(channel_id):
            return
        self._mention_active.add(channel_id)
        self._mention_at[channel_id] = self.clock()
        pending = any(not task.done() for task in self._timers.get(channel_id, {}).values())
        self._end_window(channel_id)
        if pending:
            _debug(f"channel {channel_id}: answering a mention, skipping this window")

    def mention_reply_finished(self, channel_id):
        if not self.enabled_for(channel_id):
            return
        self._mention_active.discard(channel_id)
        self._mention_at[channel_id] = self.clock()
        self.note_bot_spoke(channel_id)

    def note_bot_spoke(self, channel_id):
        """nabemono sent a message here: the next messages get an immediate reply check."""
        if self.enabled_for(channel_id) and AUTONOMY_REPLY_FOLLOWUP_MESSAGES > 0:
            self._followups_left[channel_id] = AUTONOMY_REPLY_FOLLOWUP_MESSAGES

    def forget(self):
        """Short-term memory was cleared: nabemono's messages are gone, so drop the
        pending follow-up reply checks and the record of replies to nabemono."""
        for channel_id, timers in self._timers.items():
            reply = timers.pop(REPLY, None)
            if reply is not None and not reply.done():
                reply.cancel()
        self._followups_left.clear()
        self._replying_to_bot.clear()
        _debug("memory cleared: follow-up reply checks dropped")

    def _mention_since(self, channel_id, since):
        """Whether nabemono is answering, or has answered, a mention since the time since."""
        if channel_id in self._mention_active:
            return True
        last = self._mention_at.get(channel_id)
        return last is not None and since is not None and last >= since

    def startup_summary(self):
        if not self.channel_ids:
            return "no channel set; set CHANNEL_ID to enable autonomous replies"
        detail = "detailed logging on" if _verbose else "detailed logging off (--log-autonomy)"
        return f"{self.status()}; {detail}"

    def status(self):
        state = "paused" if self.paused else "on"
        channels = ", ".join(str(c) for c in sorted(self.channel_ids)) or "none"
        return f"autonomy {state}; channels: {channels}"

    async def _wait_then_check(self, channel_id, kind, delay, window_start):
        try:
            await asyncio.sleep(delay)
            if kind == REPLY and channel_id in self._busy:
                # A decision or reply is still running; check this message as soon as it
                # finishes rather than dropping it. A newer message cancels this wait.
                _debug(f"channel {channel_id}: reply check: busy, checking once it's free")
                while channel_id in self._busy:
                    await asyncio.sleep(BUSY_POLL_SECONDS)
        except asyncio.CancelledError:
            return
        if kind == JOIN:
            # The join check closes the window; the reply check leaves it open for the join check.
            self._timers.pop(channel_id, None)
            self._first_pending.pop(channel_id, None)
        await self.check(channel_id, window_start, kind=kind)

    def _record_decision(
        self,
        *,
        message_id,
        channel_id,
        kind,
        decision,
        threshold,
        acted,
        outcome,
        resolved_target_id=None,
    ):
        if self._on_decision is None:
            return
        target_message_id = None
        if resolved_target_id is not None:
            target_message_id = int(resolved_target_id)
        else:
            raw_target = str(decision.get("target_message_id") or "").strip()
            if raw_target:
                try:
                    target_message_id = int(raw_target)
                except ValueError:
                    target_message_id = None
        target_probs = decision.get("target_probabilities") or {}
        target_probability = (
            target_probs.get(str(target_message_id))
            if target_message_id is not None
            else None
        )
        message_target_probability = target_probs.get(str(message_id))
        record = AutonomyDecisionRecord(
            message_id=int(message_id),
            channel_id=int(channel_id),
            kind=kind,
            model=GEMINI_DECISION_MODEL,
            timestamp=datetime.now(timezone.utc),
            respond=bool(decision["respond"]),
            confidence=float(decision["confidence"]),
            threshold=float(threshold),
            acted=bool(acted),
            outcome=outcome,
            target_message_id=target_message_id,
            target_probability=target_probability,
            message_target_probability=message_target_probability,
            reason=str(decision.get("reason") or ""),
        )
        try:
            self._on_decision(record)
        except Exception as error:
            print(f"[AUTONOMY ERROR]: failed to record decision: {type(error).__name__}: {error}")

    async def check(self, channel_id, window_start=None, kind=JOIN):
        name = CHECK_NAMES[kind]
        if self.paused or channel_id in self._busy:
            return
        started = self.clock()
        if self._mention_since(channel_id, window_start):
            _debug(f"channel {channel_id}: {name}: nabemono answered a mention during this window, skipping")
            return
        messages = self.memory.get_messages(channel_id)
        if not messages:
            return
        latest_id = messages[-1].id
        _debug(
            f"channel {channel_id}: {name}: deciding over {len(messages)} messages "
            f"({messages[0].id} … {latest_id})"
        )
        replying_to_bot = frozenset(self._replying_to_bot.get(channel_id, []))
        self._busy.add(channel_id)
        try:
            try:
                decision = await self.decide(messages, kind, replying_to_bot)
            except Exception as error:
                print(f"[AUTONOMY ERROR]: {name}: {type(error).__name__}: {error}")
                return
            if decision is None:
                _debug(f"channel {channel_id}: {name}: decision unreadable, staying quiet")
                return
            threshold = _min_confidence(kind)
            act = decision["respond"] and decision["confidence"] >= threshold
            _debug(
                f"channel {channel_id}: {name}: confidence {decision['confidence']:.2f} "
                f"(threshold {threshold:.2f}) respond={decision['respond']} -> "
                f"{'reply' if act else 'stay quiet'}; target={decision['target_message_id'] or 'latest'}; "
                f"reason={decision['reason']!r}"
            )
            if not act:
                self._record_decision(
                    message_id=latest_id,
                    channel_id=channel_id,
                    kind=kind,
                    decision=decision,
                    threshold=threshold,
                    acted=False,
                    outcome="stay quiet",
                )
                return
            if self._mention_since(channel_id, started):
                _debug(f"channel {channel_id}: {name}: nabemono answered a mention while deciding, skipping")
                self._record_decision(
                    message_id=latest_id,
                    channel_id=channel_id,
                    kind=kind,
                    decision=decision,
                    threshold=threshold,
                    acted=False,
                    outcome="skipped (mention)",
                )
                return
            current = self.memory.get_messages(channel_id)
            if not current or current[-1].id != latest_id:
                # Someone posted while deciding; their message restarts the timers.
                _debug(f"channel {channel_id}: {name}: moved on while deciding, skipping")
                self._record_decision(
                    message_id=latest_id,
                    channel_id=channel_id,
                    kind=kind,
                    decision=decision,
                    threshold=threshold,
                    acted=False,
                    outcome="skipped (moved on)",
                )
                return
            target = next(
                (m for m in current if str(m.id) == decision["target_message_id"]), current[-1]
            )
            self._record_decision(
                message_id=latest_id,
                channel_id=channel_id,
                kind=kind,
                decision=decision,
                threshold=threshold,
                acted=True,
                outcome="reply",
                resolved_target_id=target.id,
            )
            if kind == REPLY:
                # Answered as a direct reply: this window's join check has nothing left to do.
                self._end_window(channel_id, keep=asyncio.current_task())
            _log(
                f"channel {channel_id}: {name}: replying to message {target.id} from {target.author.name} "
                f"(confidence {decision['confidence']:.2f}): {decision['reason']}"
            )
            try:
                await self.respond(target, kind)
                self.note_bot_spoke(channel_id)
            except Exception as error:
                # This runs in a background timer task; log instead of losing the error.
                print(f"[AUTONOMY ERROR]: {name}: reply failed: {type(error).__name__}: {error}")
        finally:
            self._busy.discard(channel_id)
