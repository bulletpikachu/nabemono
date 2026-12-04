"""Per-channel turn serialization and in-flight interruption handling.

Ensures at most one reply runs per channel at a time, while allowing new messages
(from anyone, with or without an @-mention) to cancel and restart an uncommitted
in-flight turn when the Gemini Decisions API judges that the message amends,
clarifies, or retracts the active request.
"""

import asyncio
from collections import deque
from dataclasses import dataclass, field
import time

from src import gemini, vision
from src.config import (
    GEMINI_DECISION_MODEL,
    TURN_INTERRUPT_MAX_SETTLE_SECONDS,
    TURN_INTERRUPT_OTHER_AUTHOR_CONFIDENCE,
    TURN_INTERRUPT_SAME_AUTHOR_CONFIDENCE,
    TURN_INTERRUPT_SAME_AUTHOR_MENTION_CONFIDENCE,
    TURN_INTERRUPT_SETTLE_SECONDS,
    TURN_MAX_INTERRUPTIONS,
)
from src.prompts import clean_content, load_interrupt_check


def _field(obj, name):
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _step_text(step):
    content = step.get("content")
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""


def _clean_text(message):
    if getattr(message, "mentions", None):
        raw = clean_content(message)
    else:
        raw = getattr(message, "content", None) or ""
    return " ".join(raw.split())


def _format_message_line(message):
    text = _clean_text(message)
    for image in getattr(message, "images", None) or []:
        text += " " + (
            vision.native_placeholder(image, attached=False)
            if vision.native_mode()
            else vision.image_placeholder(image)
        )
    author = getattr(getattr(message, "author", None), "name", None) or "unknown"
    reply_context = getattr(message, "reply_context", None)
    marker = f" ({reply_context})" if reply_context else ""
    return f"[{message.id}] {author}{marker}: {text.strip()}"


def _build_interrupt_transcript(messages):
    lines = []
    for message in messages:
        lines.append(_format_message_line(message))
        for step in getattr(message, "steps_dump", None) or []:
            if step.get("type") == "assistant_message" and _step_text(step).strip():
                lines.append(f"[reply] nabemono: {' '.join(_step_text(step).split())}")
    return "\n".join(lines)


def parse_interrupt_decision(result):
    """Parse the Decisions API result into an interruption decision dict, or None."""
    answers = _field(result, "answers") or {}
    interrupt = _field(answers, "interrupt")
    try:
        probability = float(_field(interrupt, "noul"))
    except (TypeError, ValueError):
        return None
    probability = max(0.0, min(1.0, probability))
    return {
        "interrupt": probability >= 0.5,
        "confidence": probability,
        "reason": f"p(yes)={probability:.2f}",
    }


async def decide_interrupt(messages, active_messages, new_message):
    """Ask the Gemini Decisions API whether new_message amends the active in-flight turn."""
    transcript = _build_interrupt_transcript(messages)
    active_lines = "\n".join(_format_message_line(m) for m in active_messages)
    new_line = _format_message_line(new_message)
    input_text = (
        f"Discord conversation, oldest first:\n{transcript}\n\n"
        f"nabemono is currently answering (reply not sent yet):\n{active_lines}\n\n"
        f"New message that just arrived:\n{new_line}\n"
    )
    questions = {
        "interrupt": {
            "type": "noul",
            "instructions": load_interrupt_check(),
        }
    }
    result = await gemini.decide(GEMINI_DECISION_MODEL, input_text, questions)
    return parse_interrupt_decision(result)


@dataclass
class TurnContext:
    """Context passed to the turn responder for one attempt."""

    owner_message: object
    anchor_message: object
    autonomous: object
    exclude_message_ids: frozenset
    _mark_committed: object

    def mark_committed(self):
        self._mark_committed()


@dataclass
class _Turn:
    channel_id: int
    owner_message: object
    anchor_message: object
    autonomous: object = False
    counts_as_mention: bool = True
    done_future: object = None
    active_messages: list = field(default_factory=list)
    committed: bool = False
    interruptions: int = 0
    settling: bool = False
    settle_started_at: float = None
    settle_deadline: float = 0.0
    settle_event: asyncio.Event = field(default_factory=asyncio.Event)
    restart_requested: bool = False
    attempt_task: object = None
    pending_checks: deque = field(default_factory=deque)
    check_task: object = None

    def __post_init__(self):
        if not self.active_messages:
            self.active_messages = [self.owner_message]


@dataclass
class _ChannelState:
    queue: deque = field(default_factory=deque)
    active: _Turn = None
    worker: object = None
    pending_mentions: int = 0


class TurnCoordinator:
    """Serializes replies per channel and manages in-flight turn interruptions."""

    def __init__(
        self,
        memory,
        respond,
        *,
        decide_fn=None,
        on_mention_started=None,
        on_mention_finished=None,
        clock=time.monotonic,
    ):
        self.memory = memory
        self.respond = respond
        self.decide = decide_fn or decide_interrupt
        self._on_mention_started = on_mention_started
        self._on_mention_finished = on_mention_finished
        self.clock = clock
        self._channels = {}

    def _state(self, channel_id):
        state = self._channels.get(channel_id)
        if state is None:
            state = _ChannelState()
            self._channels[channel_id] = state
        return state

    def _acquire_mention(self, channel_id):
        state = self._state(channel_id)
        state.pending_mentions += 1
        if state.pending_mentions == 1 and self._on_mention_started:
            self._on_mention_started(channel_id)

    def _release_mention(self, channel_id):
        state = self._channels.get(channel_id)
        if state is None or state.pending_mentions <= 0:
            return
        state.pending_mentions -= 1
        if state.pending_mentions == 0 and self._on_mention_finished:
            self._on_mention_finished(channel_id)

    def _can_interrupt(self, turn):
        if turn is None or turn.committed or turn.autonomous == "join":
            return False
        if turn.settling:
            return True
        if turn.attempt_task is not None and turn.attempt_task.done():
            return False
        return turn.interruptions < TURN_MAX_INTERRUPTIONS

    def has_interruptible_turn(self, channel_id):
        state = self._channels.get(channel_id)
        if state is None:
            return False
        return self._can_interrupt(state.active)

    def _threshold_for(self, turn, new_message, mentioned):
        owner_id = getattr(getattr(turn.owner_message, "author", None), "id", None)
        new_id = getattr(getattr(new_message, "author", None), "id", None)
        same_author = owner_id is not None and new_id == owner_id
        if same_author:
            return (
                TURN_INTERRUPT_SAME_AUTHOR_MENTION_CONFIDENCE
                if mentioned
                else TURN_INTERRUPT_SAME_AUTHOR_CONFIDENCE
            )
        return TURN_INTERRUPT_OTHER_AUTHOR_CONFIDENCE

    def submit_message(self, message, *, mentioned=True):
        """Handle an incoming human message in any channel.

        If an uncommitted interruptible turn is active in the channel, evaluate
        whether this message amends it; otherwise enqueue mentions directly and
        ignore non-mentions.
        """
        channel_id = message.channel.id
        state = self._state(channel_id)
        if mentioned:
            self._acquire_mention(channel_id)

        active = state.active
        if self._can_interrupt(active):
            active.pending_checks.append((message, mentioned))
            if active.check_task is None or active.check_task.done():
                active.check_task = asyncio.create_task(
                    self._run_check_loop(state, active)
                )
            return

        if mentioned:
            self._enqueue_turn(state, message, autonomous=False, count_mention=False)

    async def submit_autonomous(self, target, kind):
        """Enqueue an autonomous reply ('reply' or 'join') and wait for it to finish."""
        channel_id = target.channel.id
        state = self._state(channel_id)
        loop = asyncio.get_running_loop()
        done_future = loop.create_future()
        self._enqueue_turn(
            state,
            target,
            autonomous=kind,
            count_mention=False,
            done_future=done_future,
        )
        return await done_future

    def _enqueue_turn(
        self,
        state,
        message,
        *,
        autonomous,
        count_mention,
        done_future=None,
    ):
        channel_id = message.channel.id
        if count_mention and not autonomous:
            self._acquire_mention(channel_id)
        turn = _Turn(
            channel_id=channel_id,
            owner_message=message,
            anchor_message=message,
            autonomous=autonomous,
            counts_as_mention=not autonomous,
            done_future=done_future,
        )
        state.queue.append(turn)
        if state.worker is None or state.worker.done():
            state.worker = asyncio.create_task(self._channel_worker(channel_id, state))

    async def _run_check_loop(self, state, turn):
        while turn.pending_checks:
            new_message, mentioned = turn.pending_checks.popleft()
            if state.active is not turn or not self._can_interrupt(turn):
                if mentioned:
                    self._enqueue_turn(state, new_message, autonomous=False, count_mention=False)
                continue

            should_interrupt = await self._check_interrupt(state, turn, new_message, mentioned)
            if should_interrupt and state.active is turn and self._can_interrupt(turn):
                self._apply_interruption(state, turn, new_message, mentioned)
            elif mentioned:
                self._enqueue_turn(state, new_message, autonomous=False, count_mention=False)

    async def _check_interrupt(self, state, turn, new_message, mentioned):
        queued_ids = {t.owner_message.id for t in state.queue}
        queued_ids.discard(new_message.id)
        messages = [
            m for m in self.memory.get_messages(turn.channel_id) if m.id not in queued_ids
        ]
        try:
            decision = await self.decide(messages, list(turn.active_messages), new_message)
        except Exception as error:
            print(f"[TURN ERROR]: interrupt check: {type(error).__name__}: {error}")
            return False
        if decision is None:
            return False
        threshold = self._threshold_for(turn, new_message, mentioned)
        return bool(decision.get("interrupt") and decision.get("confidence", 0.0) >= threshold)

    def _apply_interruption(self, state, turn, new_message, mentioned):
        turn.anchor_message = new_message
        turn.active_messages.append(new_message)
        if mentioned:
            if turn.counts_as_mention:
                self._release_mention(turn.channel_id)
            else:
                turn.counts_as_mention = True

        now = self.clock()
        if not turn.settling:
            turn.interruptions += 1
            turn.settling = True
            turn.settle_started_at = now
            turn.settle_deadline = now + TURN_INTERRUPT_SETTLE_SECONDS
            turn.restart_requested = True
            if turn.attempt_task is not None and not turn.attempt_task.done():
                turn.attempt_task.cancel()
        else:
            max_deadline = (turn.settle_started_at or now) + TURN_INTERRUPT_MAX_SETTLE_SECONDS
            turn.settle_deadline = min(now + TURN_INTERRUPT_SETTLE_SECONDS, max_deadline)
            turn.settle_event.set()

        print(
            f"[TURN]: channel {turn.channel_id}: message {new_message.id} "
            f"from {getattr(new_message.author, 'name', 'unknown')} interrupted "
            f"turn {turn.owner_message.id} (#{turn.interruptions})"
        )

    async def _wait_settle(self, turn):
        try:
            while True:
                turn.settle_event.clear()
                remaining = turn.settle_deadline - self.clock()
                if remaining > 0:
                    try:
                        await asyncio.wait_for(turn.settle_event.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        pass
                    continue
                if turn.check_task is not None and not turn.check_task.done():
                    max_deadline = (turn.settle_started_at or 0.0) + TURN_INTERRUPT_MAX_SETTLE_SECONDS
                    cap_remaining = max_deadline - self.clock()
                    if cap_remaining > 0:
                        await asyncio.wait_for(
                            asyncio.shield(turn.check_task),
                            timeout=cap_remaining,
                        )
                        if self.clock() < turn.settle_deadline:
                            continue
                break
        except asyncio.TimeoutError:
            pass
        finally:
            turn.settling = False
            turn.settle_started_at = None

    async def _channel_worker(self, channel_id, state):
        try:
            while state.queue:
                turn = state.queue.popleft()
                state.active = turn
                error = None
                try:
                    await self._run_turn(state, turn)
                except asyncio.CancelledError:
                    if turn.done_future is not None and not turn.done_future.done():
                        turn.done_future.cancel()
                    raise
                except Exception as exc:
                    error = exc
                    if turn.done_future is None:
                        print(f"[TURN ERROR]: channel {channel_id}: {type(exc).__name__}: {exc}")
                finally:
                    state.active = None
                    if turn.counts_as_mention:
                        self._release_mention(channel_id)
                    if turn.done_future is not None and not turn.done_future.done():
                        if error is not None:
                            turn.done_future.set_exception(error)
                        else:
                            turn.done_future.set_result(None)
        finally:
            if state.worker is asyncio.current_task():
                state.worker = None

    async def _run_turn(self, state, turn):
        while True:
            if turn.settling:
                await self._wait_settle(turn)
            turn.restart_requested = False

            def mark_committed():
                turn.committed = True

            excluded = frozenset(t.owner_message.id for t in state.queue)
            context = TurnContext(
                owner_message=turn.owner_message,
                anchor_message=turn.anchor_message,
                autonomous=turn.autonomous,
                exclude_message_ids=excluded,
                _mark_committed=mark_committed,
            )
            turn.attempt_task = asyncio.create_task(self.respond(context))
            try:
                await turn.attempt_task
                return
            except asyncio.CancelledError:
                if not turn.restart_requested:
                    if turn.attempt_task is not None and not turn.attempt_task.done():
                        turn.attempt_task.cancel()
                    raise
                turn.restart_requested = False
                await self._wait_settle(turn)

    async def close(self):
        """Cancel all active workers and pending checks cleanly."""
        tasks = []
        for state in list(self._channels.values()):
            if state.active is not None:
                if state.active.attempt_task is not None and not state.active.attempt_task.done():
                    state.active.attempt_task.cancel()
                    tasks.append(state.active.attempt_task)
                if state.active.check_task is not None and not state.active.check_task.done():
                    state.active.check_task.cancel()
                    tasks.append(state.active.check_task)
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
                tasks.append(state.worker)
            while state.queue:
                queued = state.queue.popleft()
                if queued.done_future is not None and not queued.done_future.done():
                    queued.done_future.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._channels.clear()
