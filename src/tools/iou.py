from __future__ import annotations

import json
from typing import Any

from src.config import IOU_DEFAULT_CURRENCY
from src.iou.models import (
    IouError,
    ProposalLeg,
    format_balance_summary,
    format_cents,
    normalize_currency,
    parse_amount_cents,
    split_amount_cents,
)
from src.iou.resolve import display_label, resolve_discord_user, resolve_user_label
from src.iou.service import iou_service
from src.iou.views import IouProposalView, build_proposal_embed
from src.tool_registry import tool


def _guild_id_from_message(original_message: Any) -> int | None:
    guild = getattr(original_message, "guild", None)
    return getattr(guild, "id", None) if guild is not None else None


def _channel_id_from_message(original_message: Any) -> int | None:
    channel = getattr(original_message, "channel", None)
    return getattr(channel, "id", None) if channel is not None else None


@tool(
    description=(
        "Check the requesting user's current IOU balances. "
        "Optionally filter by a specific other_user (mention, ID, or username) or currency. "
        "Positive net_cents means the other person owes the requesting user; "
        "negative means the requesting user owes them."
    ),
    parameters={
        "type": "object",
        "properties": {
            "other_user": {
                "type": "string",
                "description": "Optional user mention, user ID, or username to check balance with.",
            },
            "currency": {
                "type": "string",
                "description": f"Optional 3-letter currency filter (default: all currencies; primary is {IOU_DEFAULT_CURRENCY}).",
            },
        },
    },
    committing=False,
    autonomy_allowed=False,
)
async def iou_balance(
    original_message: Any,
    other_user: str | None = None,
    currency: str | None = None,
) -> str:
    print("[TOOL] iou_balance")
    requester = original_message.author
    requester_id = int(requester.id)

    resolved_other = None
    if other_user is not None and str(other_user).strip():
        resolved_other = resolve_discord_user(
            original_message,
            other_user,
            store=iou_service.store,
            reject_bot=False,
        )
        if resolved_other.user_id == requester_id:
            raise IouError("you don't have an IOU balance with yourself")

    balances = iou_service.get_balances(
        requester_id,
        other_user_id=resolved_other.user_id if resolved_other is not None else None,
        currency=currency,
    )

    entries = []
    totals_by_currency: dict[str, int] = {}
    for bal in balances:
        other_label = (
            resolved_other.label
            if resolved_other is not None and resolved_other.user_id == bal.other_user_id
            else resolve_user_label(
                bal.other_user_id,
                message=original_message,
                store=iou_service.store,
            )
        )
        totals_by_currency[bal.currency] = (
            totals_by_currency.get(bal.currency, 0) + bal.net_cents
        )
        entries.append(
            {
                "other_user_id": bal.other_user_id,
                "other_label": other_label,
                "currency": bal.currency,
                "net_cents": bal.net_cents,
                "formatted_amount": format_cents(abs(bal.net_cents), bal.currency),
                "summary": format_balance_summary(
                    bal.net_cents,
                    other_label=other_label,
                    currency=bal.currency,
                ),
            }
        )

    payload: dict[str, Any] = {
        "user_id": requester_id,
        "count": len(entries),
        "balances": entries,
        "net_totals": {
            cur: {
                "net_cents": net,
                "formatted": format_cents(net, cur),
            }
            for cur, net in totals_by_currency.items()
        },
    }
    if resolved_other is not None:
        payload["filtered_user"] = {
            "user_id": resolved_other.user_id,
            "label": resolved_other.label,
        }
    return json.dumps(payload, ensure_ascii=False)


@tool(
    description=(
        "View the requesting user's logged IOU transactions with timestamps and notes. "
        "Optionally filter by other_user, limit (1-50), or include_voided=true to inspect voided entries."
    ),
    parameters={
        "type": "object",
        "properties": {
            "other_user": {
                "type": "string",
                "description": "Optional user mention, user ID, or username to filter transactions with.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum number of recent transactions to return (default 15).",
            },
            "include_voided": {
                "type": "boolean",
                "description": "Set true to include voided transactions (default false).",
            },
        },
    },
    committing=False,
    autonomy_allowed=False,
)
async def iou_history(
    original_message: Any,
    other_user: str | None = None,
    limit: int = 15,
    include_voided: bool = False,
) -> str:
    print("[TOOL] iou_history")
    requester_id = int(original_message.author.id)

    resolved_other = None
    if other_user is not None and str(other_user).strip():
        resolved_other = resolve_discord_user(
            original_message,
            other_user,
            store=iou_service.store,
            reject_bot=False,
        )
        if resolved_other.user_id == requester_id:
            raise IouError("you cannot filter IOU history with yourself")

    txs = iou_service.list_history(
        requester_id,
        other_user_id=resolved_other.user_id if resolved_other is not None else None,
        include_voided=bool(include_voided),
        limit=limit,
    )

    entries = []
    for tx in txs:
        payer_label = resolve_user_label(
            tx.payer_id,
            message=original_message,
            store=iou_service.store,
        )
        recipient_label = resolve_user_label(
            tx.recipient_id,
            message=original_message,
            store=iou_service.store,
        )
        formatted = format_cents(tx.amount_cents, tx.currency)
        verb = "paid for" if tx.kind == "expense" else "paid back"
        summary = f"#{tx.id}: {payer_label} {verb} {recipient_label} {formatted}"
        if tx.note:
            summary += f" ({tx.note})"
        if tx.is_voided:
            summary += " [VOIDED]"
        entries.append(
            {
                "id": tx.id,
                "batch_id": tx.batch_id,
                "kind": tx.kind,
                "payer_id": tx.payer_id,
                "payer_label": payer_label,
                "recipient_id": tx.recipient_id,
                "recipient_label": recipient_label,
                "amount_cents": tx.amount_cents,
                "formatted_amount": formatted,
                "currency": tx.currency,
                "note": tx.note,
                "created_at": tx.created_at,
                "voided": tx.is_voided,
                "voided_at": tx.voided_at,
                "void_reason": tx.void_reason,
                "summary": summary,
            }
        )

    return json.dumps(
        {
            "user_id": requester_id,
            "count": len(entries),
            "transactions": entries,
        },
        ensure_ascii=False,
    )


@tool(
    description=(
        "Propose an IOU expense, settlement, or void as an interactive Confirm/Cancel card attached to your reply. "
        "This tool NEVER modifies any balance directly — the requesting user must click Confirm on the card (expires in 24 hours). "
        "Only call this when the user explicitly intends to log, settle, or void a real amount; ignore jokes, sarcasm, or vague remarks. "
        "Keep your reply text brief because the card displays all amounts, notes, and before/after balance previews."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["expense", "settlement", "void"],
                "description": "Type of proposal: 'expense' (someone paid for someone), 'settlement' (repayment), or 'void' (cancel an existing transaction).",
            },
            "who_paid": {
                "type": "string",
                "enum": ["me", "other"],
                "description": "For expense: 'me' (requesting user paid; default) or 'other' (other_user paid for requester). For settlement: omit to infer from current balance, or specify 'me'/'other'.",
            },
            "other_user": {
                "type": "string",
                "description": "Counterparty mention, ID, or username for a single-person expense or settlement.",
            },
            "amount": {
                "type": "number",
                "minimum": 0.01,
                "description": "Total amount in dollars (or currency units). Required for expense unless using 'splits'; optional for settlement (omit to settle full balance).",
            },
            "split_with": {
                "type": "array",
                "items": {"type": "string"},
                "description": "For expense when who_paid='me': list of users to split 'amount' evenly with.",
            },
            "include_payer": {
                "type": "boolean",
                "description": "Used with split_with (default true): true splits across all listed users plus the requester; false splits only among split_with.",
            },
            "splits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "user": {"type": "string"},
                        "amount": {"type": "number", "minimum": 0.01},
                    },
                    "required": ["user", "amount"],
                },
                "description": "For expense when who_paid='me': custom per-person amounts [{user, amount}].",
            },
            "transaction_id": {
                "type": "integer",
                "minimum": 1,
                "description": "Transaction ID to void (required when action='void').",
            },
            "note": {
                "type": "string",
                "description": "Optional note for expense/settlement (e.g. 'dinner', 'venmo') or reason for void.",
            },
            "currency": {
                "type": "string",
                "description": f"Optional 3-letter currency code (default {IOU_DEFAULT_CURRENCY}).",
            },
        },
        "required": ["action"],
    },
    committing=False,
    autonomy_allowed=False,
)
async def iou_propose(
    original_message: Any,
    action: str,
    who_paid: str | None = None,
    other_user: str | None = None,
    amount: float | None = None,
    split_with: list[str] | None = None,
    include_payer: bool = True,
    splits: list[dict[str, Any]] | None = None,
    transaction_id: int | None = None,
    note: str | None = None,
    currency: str | None = None,
) -> str:
    print(f"[TOOL] iou_propose ({action})")
    requester = original_message.author
    requester_id = int(requester.id)
    requester_label = display_label(requester)
    guild_id = _guild_id_from_message(original_message)
    channel_id = _channel_id_from_message(original_message)

    if action == "expense":
        effective_who_paid = who_paid or "me"
        cur = normalize_currency(currency, default=iou_service.default_currency)
        mode_count = sum(
            bool(x)
            for x in (
                other_user is not None and str(other_user).strip(),
                split_with,
                splits,
            )
        )
        if mode_count != 1:
            raise IouError(
                "for action='expense', provide exactly one of other_user, split_with, or splits"
            )

        legs: list[ProposalLeg] = []
        if other_user is not None and str(other_user).strip():
            if amount is None:
                raise IouError("amount is required for an expense")
            amount_cents = parse_amount_cents(amount)
            resolved = resolve_discord_user(
                original_message,
                other_user,
                store=iou_service.store,
                reject_bot=True,
            )
            if resolved.user_id == requester_id:
                raise IouError("you cannot record an IOU with yourself")
            if effective_who_paid == "me":
                legs.append(
                    ProposalLeg(
                        payer_id=requester_id,
                        recipient_id=resolved.user_id,
                        amount_cents=amount_cents,
                        currency=cur,
                        payer_label=requester_label,
                        recipient_label=resolved.label,
                    )
                )
            else:
                legs.append(
                    ProposalLeg(
                        payer_id=resolved.user_id,
                        recipient_id=requester_id,
                        amount_cents=amount_cents,
                        currency=cur,
                        payer_label=resolved.label,
                        recipient_label=requester_label,
                    )
                )
        elif split_with:
            if effective_who_paid != "me":
                raise IouError(
                    "split_with is only supported when who_paid='me'; use other_user when someone else paid"
                )
            if amount is None:
                raise IouError("amount is required when using split_with")
            total_cents = parse_amount_cents(amount)

            effective_include_payer = bool(include_payer)
            resolved_others = []
            seen_ids: set[int] = set()
            for ref in split_with:
                resolved = resolve_discord_user(
                    original_message,
                    ref,
                    store=iou_service.store,
                    reject_bot=True,
                )
                if resolved.user_id == requester_id:
                    effective_include_payer = True
                    continue
                if resolved.user_id in seen_ids:
                    raise IouError(
                        f"duplicate user {resolved.label!r} in split_with"
                    )
                seen_ids.add(resolved.user_id)
                resolved_others.append(resolved)

            if not resolved_others:
                raise IouError("provide at least one other person in split_with")

            if effective_include_payer:
                headcount = len(resolved_others) + 1
                share_cents = total_cents // headcount
                if share_cents <= 0:
                    raise IouError(
                        f"cannot split {format_cents(total_cents, cur)} across {headcount} people"
                    )
                shares = [share_cents] * len(resolved_others)
            else:
                shares = split_amount_cents(total_cents, len(resolved_others))

            for resolved, share in zip(resolved_others, shares):
                legs.append(
                    ProposalLeg(
                        payer_id=requester_id,
                        recipient_id=resolved.user_id,
                        amount_cents=share,
                        currency=cur,
                        payer_label=requester_label,
                        recipient_label=resolved.label,
                    )
                )
        else:
            if effective_who_paid != "me":
                raise IouError(
                    "splits is only supported when who_paid='me'; use other_user when someone else paid"
                )
            assert splits is not None
            seen_ids = set()
            for item in splits:
                if not isinstance(item, dict):
                    raise IouError("each split entry must be an object with user and amount")
                user_ref = item.get("user")
                item_amount = item.get("amount")
                if user_ref is None or item_amount is None:
                    raise IouError("each split entry requires both 'user' and 'amount'")
                resolved = resolve_discord_user(
                    original_message,
                    user_ref,
                    store=iou_service.store,
                    reject_bot=True,
                )
                if resolved.user_id == requester_id:
                    continue
                if resolved.user_id in seen_ids:
                    raise IouError(
                        f"duplicate user {resolved.label!r} in splits"
                    )
                seen_ids.add(resolved.user_id)
                legs.append(
                    ProposalLeg(
                        payer_id=requester_id,
                        recipient_id=resolved.user_id,
                        amount_cents=parse_amount_cents(item_amount),
                        currency=cur,
                        payer_label=requester_label,
                        recipient_label=resolved.label,
                    )
                )
            if not legs:
                raise IouError("provide at least one other person in splits")

        proposal = iou_service.create_expense_proposal(
            requester_id=requester_id,
            requester_label=requester_label,
            legs=legs,
            currency=cur,
            note=note,
            guild_id=guild_id,
            channel_id=channel_id,
        )

    elif action == "settlement":
        if split_with or splits:
            raise IouError("split_with and splits cannot be used with action='settlement'")
        if not other_user or not str(other_user).strip():
            raise IouError("other_user is required for action='settlement'")
        resolved = resolve_discord_user(
            original_message,
            other_user,
            store=iou_service.store,
            reject_bot=True,
        )
        if resolved.user_id == requester_id:
            raise IouError("you cannot settle an IOU with yourself")
        amount_cents = parse_amount_cents(amount) if amount is not None else None
        effective_who_paid = who_paid or "auto"
        proposal = iou_service.create_settlement_proposal(
            requester_id=requester_id,
            requester_label=requester_label,
            other_user_id=resolved.user_id,
            other_user_label=resolved.label,
            amount_cents=amount_cents,
            who_paid=effective_who_paid,  # type: ignore[arg-type]
            currency=currency,
            note=note,
            guild_id=guild_id,
            channel_id=channel_id,
        )

    elif action == "void":
        if transaction_id is None:
            raise IouError("transaction_id is required for action='void'")
        if other_user or split_with or splits or amount is not None:
            raise IouError(
                "other_user, split_with, splits, and amount cannot be used with action='void'"
            )
        proposal = iou_service.create_void_proposal(
            requester_id=requester_id,
            requester_label=requester_label,
            transaction_id=int(transaction_id),
            reason=note,
            guild_id=guild_id,
            channel_id=channel_id,
        )
    else:
        raise IouError(f"unsupported action: {action!r}")

    embed = build_proposal_embed(proposal, iou_service)
    view = IouProposalView(proposal, iou_service)

    from src.response import record_reply_attachment

    attached = record_reply_attachment(embed=embed, view=view)
    if not attached:
        view.stop()

    return json.dumps(
        {
            "status": "proposed",
            "attached_to_reply": attached,
            "proposal_id": proposal.proposal_id,
            "action": proposal.action,
            "expires_at": proposal.expires_at.isoformat(),
            "note": proposal.note,
            "void_reason": proposal.void_reason,
            "transaction_id": proposal.transaction_id,
            "legs": [
                {
                    "payer_id": leg.payer_id,
                    "payer_label": leg.payer_label,
                    "recipient_id": leg.recipient_id,
                    "recipient_label": leg.recipient_label,
                    "amount_cents": leg.amount_cents,
                    "formatted_amount": format_cents(leg.amount_cents, leg.currency),
                    "currency": leg.currency,
                }
                for leg in proposal.legs
            ],
            "instruction": (
                "A Confirm/Cancel card will appear on your reply; only the requester can confirm."
            ),
        },
        ensure_ascii=False,
    )
