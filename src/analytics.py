import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import AUTONOMY_ANALYTICS_PATH, RESPONSE_ANALYTICS_PATH


def _json_default(value):
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _parse_timestamp(value) -> datetime:
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    return datetime.now(timezone.utc)


class _JsonlStore:
    def __init__(self, path: Optional[str | Path], default_path: str | Path):
        self.path = Path(path or default_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append_record(self, record) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), default=_json_default) + "\n")

    def _iter_dicts(self):
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)


@dataclass
class ResponseAnalytics:
    message_id: int              # Discord message ID of the nabemono's response
    request_message_id: int      # User message that triggered it
    channel_id: int

    model: str
    timestamp: datetime

    latency_ms: int              # Difference in time from user message to nabemono response

    input_tokens: int
    output_tokens: int
    thought_tokens: int
    tool_tokens: int
    total_tokens: int

    tool_steps: int              # Amount of steps that used a tool call
    thought_signatures: list[str] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    is_interim: bool = False     # True when this Discord message was sent mid-turn via interim_message
    cached_tokens: int = 0       # Subset of input_tokens served from Gemini prompt cache


class ResponseAnalyticsStore(_JsonlStore):
    def __init__(self, path: Optional[str | Path] = None):
        super().__init__(path, RESPONSE_ANALYTICS_PATH)

    def append(self, analytics: ResponseAnalytics) -> None:
        self._append_record(analytics)

    def load(self, limit: Optional[int] = None) -> list[ResponseAnalytics]:
        records = [self._from_dict(data) for data in self._iter_dicts()]
        records.sort(key=lambda record: record.message_id)
        if limit is not None:
            return records[:limit]
        return records

    def get_recent(self, limit: int = 10) -> list[ResponseAnalytics]:
        records = self.load()
        return list(reversed(records[-limit:])) if limit is not None else list(reversed(records))

    def find_by_message_id(self, message_id: int) -> Optional[ResponseAnalytics]:
        target_id = int(message_id)
        for data in self._iter_dicts():
            if int(data["message_id"]) == target_id:
                return self._from_dict(data)
        return None

    @staticmethod
    def _from_dict(data: dict) -> ResponseAnalytics:
        return ResponseAnalytics(
            message_id=int(data["message_id"]),
            request_message_id=int(data["request_message_id"]),
            channel_id=int(data["channel_id"]),
            model=str(data["model"]),
            timestamp=_parse_timestamp(data.get("timestamp")),
            latency_ms=int(data.get("latency_ms", 0)),
            input_tokens=int(data.get("input_tokens", 0)),
            cached_tokens=int(data.get("cached_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            thought_tokens=int(data.get("thought_tokens", 0)),
            tool_tokens=int(data.get("tool_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            tool_steps=int(data.get("tool_steps", 0)),
            thought_signatures=list(data.get("thought_signatures") or []),
            tool_results=list(data.get("tool_results") or []),
            is_interim=bool(data.get("is_interim", False)),
        )


@dataclass
class AutonomyDecisionRecord:
    message_id: int
    channel_id: int
    kind: str
    model: str
    timestamp: datetime
    respond: bool
    confidence: float
    threshold: float
    acted: bool
    outcome: str
    target_message_id: Optional[int] = None
    target_probability: Optional[float] = None
    message_target_probability: Optional[float] = None
    reason: str = ""


class AutonomyAnalyticsStore(_JsonlStore):
    def __init__(self, path: Optional[str | Path] = None):
        super().__init__(path, AUTONOMY_ANALYTICS_PATH)

    def append(self, record: AutonomyDecisionRecord) -> None:
        self._append_record(record)

    def load(self) -> list[AutonomyDecisionRecord]:
        return [self._from_dict(data) for data in self._iter_dicts()]

    def find_by_message_id(self, message_id: int) -> list[AutonomyDecisionRecord]:
        target_id = int(message_id)
        return [
            record
            for record in self.load()
            if record.message_id == target_id
            or (record.acted and record.target_message_id == target_id)
        ]

    @staticmethod
    def _from_dict(data: dict) -> AutonomyDecisionRecord:
        target_message_id = data.get("target_message_id")
        target_probability = data.get("target_probability")
        message_target_probability = data.get("message_target_probability")

        return AutonomyDecisionRecord(
            message_id=int(data["message_id"]),
            channel_id=int(data["channel_id"]),
            kind=str(data["kind"]),
            model=str(data.get("model") or ""),
            timestamp=_parse_timestamp(data.get("timestamp")),
            respond=bool(data["respond"]),
            confidence=float(data["confidence"]),
            threshold=float(data["threshold"]),
            acted=bool(data["acted"]),
            outcome=str(data.get("outcome") or ""),
            target_message_id=int(target_message_id) if target_message_id is not None else None,
            target_probability=float(target_probability) if target_probability is not None else None,
            message_target_probability=(
                float(message_target_probability)
                if message_target_probability is not None
                else None
            ),
            reason=str(data.get("reason") or ""),
        )
