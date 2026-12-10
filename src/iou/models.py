from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Literal

from src.config import IOU_DEFAULT_CURRENCY


class IouError(ValueError):
    """Domain validation or state error for IOU operations."""


VALID_KINDS: tuple[str, ...] = ("expense", "settlement")
MAX_AMOUNT_CENTS = 100_000_000  # $1,000,000.00 safety cap
MAX_NOTE_CHARS = 200
MAX_LEGS_PER_PROPOSAL = 20

_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def normalize_currency(
    currency: str | None,
    *,
    default: str = IOU_DEFAULT_CURRENCY,
) -> str:
    """Validate and normalize a 3-letter ISO currency code."""
    raw = default if currency is None else str(currency).strip()
    if not raw:
        raw = default
    normalized = raw.upper()
    if not _CURRENCY_RE.match(normalized):
        raise IouError(
            f"currency must be a 3-letter code like USD (got {currency!r})"
        )
    return normalized


def normalize_note(note: str | None) -> str | None:
    """Trim an optional note/reason and enforce length limits."""
    if note is None:
        return None
    cleaned = " ".join(str(note).strip().split())
    if not cleaned:
        return None
    if len(cleaned) > MAX_NOTE_CHARS:
        raise IouError(
            f"note must be {MAX_NOTE_CHARS} characters or fewer (got {len(cleaned)})"
        )
    return cleaned


def parse_amount_cents(value: int | float | str | Decimal) -> int:
    """Parse a positive monetary amount into exact integer cents."""
    if value is None or isinstance(value, bool):
        raise IouError("amount must be a positive number")

    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise IouError("amount must be a finite number")
        dec = Decimal(str(value))
    elif isinstance(value, str):
        cleaned = value.strip()
        if cleaned.startswith("$"):
            cleaned = cleaned[1:].strip()
        cleaned = cleaned.replace(",", "")
        if not cleaned:
            raise IouError("amount must be a positive number")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            raise IouError(f"invalid amount: {value!r}") from None
    else:
        raise IouError(f"invalid amount type: {type(value).__name__}")

    if not dec.is_finite():
        raise IouError("amount must be a finite number")

    normalized = dec.normalize()
    exponent = normalized.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        raise IouError("amount cannot have more than 2 decimal places")

    cents = int(dec * 100)
    if cents <= 0:
        raise IouError("amount must be greater than $0.00")
    if cents > MAX_AMOUNT_CENTS:
        raise IouError(
            f"amount exceeds maximum allowed ({format_cents(MAX_AMOUNT_CENTS)})"
        )
    return cents


def format_cents(amount_cents: int, currency: str = "USD") -> str:
    """Format integer cents into a human-readable currency string."""
    cur = (currency or "USD").strip().upper() or "USD"
    sign = "-" if amount_cents < 0 else ""
    abs_cents = abs(int(amount_cents))
    major, minor = divmod(abs_cents, 100)
    if cur == "USD":
        return f"{sign}${major:,}.{minor:02d}"
    return f"{sign}{major:,}.{minor:02d} {cur}"


def split_amount_cents(total_cents: int, count: int) -> list[int]:
    """Split total_cents as evenly as possible across count shares."""
    if count < 1:
        raise IouError("split count must be at least 1")
    if total_cents <= 0:
        raise IouError("amount must be greater than $0.00")
    if total_cents < count:
        raise IouError(
            f"cannot split {format_cents(total_cents)} across {count} people"
        )
    base, rem = divmod(total_cents, count)
    return [base + (1 if idx < rem else 0) for idx in range(count)]


def format_balance_summary(
    net_cents: int,
    *,
    other_label: str,
    currency: str = "USD",
) -> str:
    """Format a net balance from the viewing user's perspective."""
    if net_cents > 0:
        return f"{other_label} owes you {format_cents(net_cents, currency)}"
    if net_cents < 0:
        return f"you owe {other_label} {format_cents(-net_cents, currency)}"
    return f"{format_cents(0, currency)} with {other_label}"


def iso_to_unix(iso_str: str) -> int:
    """Convert an ISO-8601 timestamp string to integer Unix epoch seconds."""
    parsed = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


@dataclass(frozen=True)
class IouTransaction:
    id: int
    batch_id: str | None
    kind: Literal["expense", "settlement"]
    payer_id: int
    recipient_id: int
    amount_cents: int
    currency: str
    note: str | None
    created_by: int
    guild_id: int | None
    channel_id: int | None
    created_at: str
    voided_at: str | None = None
    voided_by: int | None = None
    void_reason: str | None = None

    @property
    def is_voided(self) -> bool:
        return self.voided_at is not None


@dataclass(frozen=True)
class PairBalance:
    other_user_id: int
    currency: str
    net_cents: int


@dataclass(frozen=True)
class ProposalLeg:
    payer_id: int
    recipient_id: int
    amount_cents: int
    currency: str
    payer_label: str
    recipient_label: str


@dataclass
class IouProposal:
    proposal_id: str
    action: Literal["expense", "settlement", "void"]
    requester_id: int
    requester_label: str
    legs: tuple[ProposalLeg, ...]
    currency: str
    note: str | None
    transaction_id: int | None
    void_reason: str | None
    void_target: IouTransaction | None
    guild_id: int | None
    channel_id: int | None
    created_at: datetime
    expires_at: datetime
    status: str = "pending"
    executed_transactions: tuple[IouTransaction, ...] = ()

    @property
    def total_cents(self) -> int:
        return sum(leg.amount_cents for leg in self.legs)
