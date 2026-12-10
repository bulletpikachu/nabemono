from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import threading
import uuid
from typing import Literal

from src.config import IOU_DEFAULT_CURRENCY, IOU_PROPOSAL_TTL_SECONDS
from src.iou.models import (
    IouError,
    IouProposal,
    IouTransaction,
    MAX_LEGS_PER_PROPOSAL,
    PairBalance,
    ProposalLeg,
    format_cents,
    normalize_currency,
    normalize_note,
)
from src.iou.store import IouStore


def _default_now() -> datetime:
    return datetime.now(timezone.utc)


class IouService:
    """Business logic and in-memory proposal lifecycle for IOU tracking."""

    def __init__(
        self,
        store: IouStore | None = None,
        *,
        default_currency: str = IOU_DEFAULT_CURRENCY,
        proposal_ttl_seconds: int = IOU_PROPOSAL_TTL_SECONDS,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store or IouStore()
        self.default_currency = normalize_currency(default_currency)
        self.proposal_ttl_seconds = max(1, int(proposal_ttl_seconds))
        self._now_fn = now_fn or _default_now
        self._proposal_lock = threading.Lock()

    def _now(self) -> datetime:
        current = self._now_fn()
        if current.tzinfo is None:
            return current.replace(tzinfo=timezone.utc)
        return current.astimezone(timezone.utc)

    def _resolve_settlement_leg(
        self,
        *,
        actor_id: int,
        other_user_id: int,
        amount_cents: int | None,
        who_paid: Literal["auto", "me", "other"],
        currency: str,
    ) -> tuple[int, int, int]:
        aid = int(actor_id)
        oid = int(other_user_id)
        if aid == oid:
            raise IouError("you cannot settle an IOU with yourself")
        if who_paid not in {"auto", "me", "other"}:
            raise IouError(f"invalid settlement direction: {who_paid!r}")

        net_cents = self.store.get_pairwise_balance_cents(aid, oid, currency)

        if amount_cents is None:
            if net_cents == 0:
                raise IouError(f"balance is already {format_cents(0, currency)}")
            if net_cents > 0:
                if who_paid == "me":
                    raise IouError(f"you don't owe them anything in {currency}")
                return oid, aid, net_cents
            if who_paid == "other":
                raise IouError(f"they don't owe you anything in {currency}")
            return aid, oid, -net_cents

        resolved_amount = int(amount_cents)
        if resolved_amount <= 0:
            raise IouError("amount must be greater than $0.00")

        if who_paid == "auto":
            if net_cents > 0:
                return oid, aid, resolved_amount
            if net_cents < 0:
                return aid, oid, resolved_amount
            raise IouError(
                f"current balance is {format_cents(0, currency)}; specify who paid"
            )
        if who_paid == "me":
            return aid, oid, resolved_amount
        return oid, aid, resolved_amount

    def record_expense(
        self,
        *,
        actor_id: int,
        payer_id: int,
        recipient_id: int,
        amount_cents: int,
        currency: str | None = None,
        note: str | None = None,
        guild_id: int | None = None,
        channel_id: int | None = None,
        user_labels: dict[int, str] | None = None,
    ) -> IouTransaction:
        aid = int(actor_id)
        pid = int(payer_id)
        rid = int(recipient_id)
        if pid == rid:
            raise IouError("you cannot record an IOU with yourself")
        if aid not in {pid, rid}:
            raise PermissionError("you can only record IOUs that involve yourself")

        cur = normalize_currency(currency, default=self.default_currency)
        cleaned_note = normalize_note(note)
        tx = self.store.record_transaction(
            kind="expense",
            payer_id=pid,
            recipient_id=rid,
            amount_cents=amount_cents,
            created_by=aid,
            currency=cur,
            note=cleaned_note,
            guild_id=guild_id,
            channel_id=channel_id,
            created_at=self._now(),
        )
        self.store.upsert_user_labels(user_labels)
        return tx

    def record_settlement(
        self,
        *,
        actor_id: int,
        other_user_id: int,
        amount_cents: int | None = None,
        who_paid: Literal["auto", "me", "other"] = "auto",
        currency: str | None = None,
        note: str | None = None,
        guild_id: int | None = None,
        channel_id: int | None = None,
        user_labels: dict[int, str] | None = None,
    ) -> IouTransaction:
        cur = normalize_currency(currency, default=self.default_currency)
        cleaned_note = normalize_note(note)
        payer_id, recipient_id, resolved_amount = self._resolve_settlement_leg(
            actor_id=actor_id,
            other_user_id=other_user_id,
            amount_cents=amount_cents,
            who_paid=who_paid,
            currency=cur,
        )
        tx = self.store.record_transaction(
            kind="settlement",
            payer_id=payer_id,
            recipient_id=recipient_id,
            amount_cents=resolved_amount,
            created_by=int(actor_id),
            currency=cur,
            note=cleaned_note,
            guild_id=guild_id,
            channel_id=channel_id,
            created_at=self._now(),
        )
        self.store.upsert_user_labels(user_labels)
        return tx

    def void_transaction(
        self,
        *,
        actor_id: int,
        transaction_id: int,
        reason: str | None = None,
    ) -> IouTransaction:
        return self.store.void_transaction(
            int(transaction_id),
            actor_id=int(actor_id),
            reason=reason,
            voided_at=self._now(),
        )

    def get_balances(
        self,
        user_id: int,
        *,
        other_user_id: int | None = None,
        currency: str | None = None,
    ) -> list[PairBalance]:
        cur = (
            normalize_currency(currency, default=self.default_currency)
            if currency is not None
            else None
        )
        if other_user_id is not None:
            return self.store.get_pairwise_balances(
                user_id,
                other_user_id,
                currency=cur,
            )
        return self.store.get_balances(user_id, currency=cur)

    def list_history(
        self,
        user_id: int,
        *,
        other_user_id: int | None = None,
        currency: str | None = None,
        include_voided: bool = False,
        limit: int = 15,
    ) -> list[IouTransaction]:
        cur = (
            normalize_currency(currency, default=self.default_currency)
            if currency is not None
            else None
        )
        return self.store.list_transactions(
            user_id,
            other_user_id=other_user_id,
            currency=cur,
            include_voided=include_voided,
            limit=limit,
        )

    def create_expense_proposal(
        self,
        *,
        requester_id: int,
        requester_label: str,
        legs: Sequence[ProposalLeg],
        currency: str | None = None,
        note: str | None = None,
        guild_id: int | None = None,
        channel_id: int | None = None,
    ) -> IouProposal:
        rid = int(requester_id)
        if not legs:
            raise IouError("at least one person is required for an expense")
        if len(legs) > MAX_LEGS_PER_PROPOSAL:
            raise IouError(
                f"an expense proposal can have at most {MAX_LEGS_PER_PROPOSAL} entries"
            )

        cur = normalize_currency(currency, default=self.default_currency)
        cleaned_note = normalize_note(note)
        seen_counterparties: set[int] = set()
        normalized_legs: list[ProposalLeg] = []

        for leg in legs:
            if leg.payer_id == leg.recipient_id:
                raise IouError("you cannot record an IOU with yourself")
            if rid not in {leg.payer_id, leg.recipient_id}:
                raise PermissionError(
                    "you can only propose IOUs that involve yourself"
                )
            if leg.amount_cents <= 0:
                raise IouError("every share must be greater than $0.00")
            other_id = leg.recipient_id if leg.payer_id == rid else leg.payer_id
            if other_id in seen_counterparties:
                raise IouError(
                    "duplicate user in split; list each person only once"
                )
            seen_counterparties.add(other_id)
            normalized_legs.append(
                ProposalLeg(
                    payer_id=int(leg.payer_id),
                    recipient_id=int(leg.recipient_id),
                    amount_cents=int(leg.amount_cents),
                    currency=cur,
                    payer_label=leg.payer_label,
                    recipient_label=leg.recipient_label,
                )
            )

        now = self._now()
        return IouProposal(
            proposal_id=uuid.uuid4().hex[:12],
            action="expense",
            requester_id=rid,
            requester_label=requester_label,
            legs=tuple(normalized_legs),
            currency=cur,
            note=cleaned_note,
            transaction_id=None,
            void_reason=None,
            void_target=None,
            guild_id=guild_id,
            channel_id=channel_id,
            created_at=now,
            expires_at=now + timedelta(seconds=self.proposal_ttl_seconds),
        )

    def create_settlement_proposal(
        self,
        *,
        requester_id: int,
        requester_label: str,
        other_user_id: int,
        other_user_label: str,
        amount_cents: int | None = None,
        who_paid: Literal["auto", "me", "other"] = "auto",
        currency: str | None = None,
        note: str | None = None,
        guild_id: int | None = None,
        channel_id: int | None = None,
    ) -> IouProposal:
        rid = int(requester_id)
        oid = int(other_user_id)
        cur = normalize_currency(currency, default=self.default_currency)
        cleaned_note = normalize_note(note)
        payer_id, recipient_id, resolved_amount = self._resolve_settlement_leg(
            actor_id=rid,
            other_user_id=oid,
            amount_cents=amount_cents,
            who_paid=who_paid,
            currency=cur,
        )
        payer_label = requester_label if payer_id == rid else other_user_label
        recipient_label = other_user_label if recipient_id == oid else requester_label
        now = self._now()
        return IouProposal(
            proposal_id=uuid.uuid4().hex[:12],
            action="settlement",
            requester_id=rid,
            requester_label=requester_label,
            legs=(
                ProposalLeg(
                    payer_id=payer_id,
                    recipient_id=recipient_id,
                    amount_cents=resolved_amount,
                    currency=cur,
                    payer_label=payer_label,
                    recipient_label=recipient_label,
                ),
            ),
            currency=cur,
            note=cleaned_note,
            transaction_id=None,
            void_reason=None,
            void_target=None,
            guild_id=guild_id,
            channel_id=channel_id,
            created_at=now,
            expires_at=now + timedelta(seconds=self.proposal_ttl_seconds),
        )

    def create_void_proposal(
        self,
        *,
        requester_id: int,
        requester_label: str,
        transaction_id: int,
        reason: str | None = None,
        guild_id: int | None = None,
        channel_id: int | None = None,
    ) -> IouProposal:
        rid = int(requester_id)
        tx = self.store.get_transaction(int(transaction_id))
        if tx is None:
            raise IouError(f"transaction #{int(transaction_id)} was not found")
        if tx.is_voided:
            raise IouError(f"transaction #{tx.id} is already voided")
        if rid not in {tx.created_by, tx.payer_id, tx.recipient_id}:
            raise PermissionError(
                f"you are not part of transaction #{tx.id} and cannot void it"
            )
        cleaned_reason = normalize_note(reason)
        now = self._now()
        return IouProposal(
            proposal_id=uuid.uuid4().hex[:12],
            action="void",
            requester_id=rid,
            requester_label=requester_label,
            legs=(),
            currency=tx.currency,
            note=None,
            transaction_id=tx.id,
            void_reason=cleaned_reason,
            void_target=tx,
            guild_id=guild_id,
            channel_id=channel_id,
            created_at=now,
            expires_at=now + timedelta(seconds=self.proposal_ttl_seconds),
        )

    def confirm_proposal(
        self,
        proposal: IouProposal,
        *,
        actor_id: int,
    ) -> list[IouTransaction]:
        aid = int(actor_id)
        with self._proposal_lock:
            if aid != proposal.requester_id:
                raise PermissionError(
                    "Only the person who requested this can confirm it."
                )
            if proposal.status == "confirmed":
                raise IouError("this proposal has already been confirmed")
            if proposal.status == "cancelled":
                raise IouError("this proposal was cancelled")
            if proposal.status == "expired":
                raise IouError("this proposal has expired")
            if proposal.status != "pending":
                raise IouError(f"proposal is not pending ({proposal.status})")

            now = self._now()
            if now > proposal.expires_at:
                proposal.status = "expired"
                raise IouError("this proposal has expired")

            if proposal.action in {"expense", "settlement"}:
                batch_id = proposal.proposal_id if len(proposal.legs) > 1 else None
                entries = [
                    {
                        "kind": proposal.action,
                        "payer_id": leg.payer_id,
                        "recipient_id": leg.recipient_id,
                        "amount_cents": leg.amount_cents,
                        "currency": leg.currency,
                        "note": proposal.note,
                        "created_by": proposal.requester_id,
                        "guild_id": proposal.guild_id,
                        "channel_id": proposal.channel_id,
                        "created_at": now,
                    }
                    for leg in proposal.legs
                ]
                txs = self.store.record_batch(entries, batch_id=batch_id)
                labels: dict[int, str] = {
                    proposal.requester_id: proposal.requester_label
                }
                for leg in proposal.legs:
                    labels[leg.payer_id] = leg.payer_label
                    labels[leg.recipient_id] = leg.recipient_label
                self.store.upsert_user_labels(labels)
            elif proposal.action == "void":
                if proposal.transaction_id is None:
                    raise IouError("void proposal is missing transaction_id")
                tx = self.store.void_transaction(
                    proposal.transaction_id,
                    actor_id=aid,
                    reason=proposal.void_reason,
                    voided_at=now,
                )
                txs = [tx]
            else:
                raise IouError(f"unsupported proposal action: {proposal.action!r}")

            proposal.status = "confirmed"
            proposal.executed_transactions = tuple(txs)
            return txs

    def cancel_proposal(
        self,
        proposal: IouProposal,
        *,
        actor_id: int,
    ) -> IouProposal:
        aid = int(actor_id)
        with self._proposal_lock:
            if aid != proposal.requester_id:
                raise PermissionError(
                    "Only the person who requested this can cancel it."
                )
            if proposal.status == "confirmed":
                raise IouError("this proposal has already been confirmed")
            if proposal.status == "cancelled":
                raise IouError("this proposal was already cancelled")
            if proposal.status == "expired":
                raise IouError("this proposal has expired")
            if proposal.status != "pending":
                raise IouError(f"proposal is not pending ({proposal.status})")
            proposal.status = "cancelled"
            return proposal

    def expire_proposal(self, proposal: IouProposal) -> bool:
        with self._proposal_lock:
            if proposal.status != "pending":
                return False
            proposal.status = "expired"
            return True


iou_service = IouService()
