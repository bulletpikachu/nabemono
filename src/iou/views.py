from __future__ import annotations

from collections.abc import Sequence

import discord

from src.iou.models import (
    IouError,
    IouProposal,
    IouTransaction,
    format_balance_summary,
    format_cents,
    iso_to_unix,
)
from src.iou.resolve import resolve_user_label
from src.iou.service import IouService


def _proposal_title(proposal: IouProposal) -> str:
    if proposal.action == "expense":
        return "IOU Split Proposal" if len(proposal.legs) > 1 else "IOU Proposal"
    if proposal.action == "settlement":
        return "Settlement Proposal"
    return "Void Transaction Proposal"


def _confirmed_title(proposal: IouProposal) -> str:
    if proposal.action == "expense":
        return "✅ IOUs Recorded" if len(proposal.legs) > 1 else "✅ IOU Recorded"
    if proposal.action == "settlement":
        return "✅ Settlement Recorded"
    return "✅ Transaction Voided"


def _leg_delta_for_requester(leg_kind: str, payer_id: int, recipient_id: int, amount_cents: int, requester_id: int) -> int:
    """Return signed delta on net(requester, other) for this leg."""
    if payer_id == requester_id:
        return amount_cents
    return -amount_cents


def _balance_preview_line(
    before_cents: int,
    after_cents: int,
    *,
    other_label: str,
    currency: str,
) -> str:
    before_text = format_balance_summary(before_cents, other_label=other_label, currency=currency)
    after_text = format_balance_summary(after_cents, other_label=other_label, currency=currency)
    return f"Balance: {before_text} → **{after_text}**"


def build_proposal_embed(
    proposal: IouProposal,
    service: IouService,
) -> discord.Embed:
    expires_unix = int(proposal.expires_at.timestamp())

    if proposal.action in {"expense", "settlement"}:
        lines: list[str] = []
        for leg in proposal.legs:
            other_id = (
                leg.recipient_id
                if leg.payer_id == proposal.requester_id
                else leg.payer_id
            )
            other_label = (
                leg.recipient_label
                if leg.payer_id == proposal.requester_id
                else leg.payer_label
            )
            amount_text = format_cents(leg.amount_cents, leg.currency)
            if proposal.action == "expense":
                headline = (
                    f"<@{leg.payer_id}> paid **{amount_text}** for <@{leg.recipient_id}>"
                )
            else:
                headline = (
                    f"<@{leg.payer_id}> paid **{amount_text}** back to <@{leg.recipient_id}>"
                )
            before_cents = service.store.get_pairwise_balance_cents(
                proposal.requester_id,
                other_id,
                leg.currency,
            )
            delta = _leg_delta_for_requester(
                proposal.action,
                leg.payer_id,
                leg.recipient_id,
                leg.amount_cents,
                proposal.requester_id,
            )
            preview = _balance_preview_line(
                before_cents,
                before_cents + delta,
                other_label=other_label,
                currency=leg.currency,
            )
            lines.append(f"• {headline}\n  {preview}")

        description = "\n".join(lines)
        if len(proposal.legs) > 1:
            description = (
                f"**Total:** {format_cents(proposal.total_cents, proposal.currency)}\n\n"
                + description
            )
        embed = discord.Embed(
            title=_proposal_title(proposal),
            description=description,
            color=discord.Color.blurple(),
        )
        if proposal.note:
            embed.add_field(name="Note", value=proposal.note, inline=False)
    else:
        tx = proposal.void_target
        if tx is not None:
            tx_unix = iso_to_unix(tx.created_at)
            amount_text = format_cents(tx.amount_cents, tx.currency)
            verb = "paid for" if tx.kind == "expense" else "paid back"
            other_id = (
                tx.recipient_id
                if tx.payer_id == proposal.requester_id
                else tx.payer_id
            )
            lines = [
                f"**Transaction:** `#{tx.id}` (<t:{tx_unix}:f>)",
                f"<@{tx.payer_id}> {verb} <@{tx.recipient_id}> **{amount_text}**",
            ]
            if tx.note:
                lines.append(f"**Original Note:** {tx.note}")
            if proposal.requester_id in {tx.payer_id, tx.recipient_id}:
                other_label = resolve_user_label(other_id, store=service.store)
                before_cents = service.store.get_pairwise_balance_cents(
                    proposal.requester_id,
                    other_id,
                    tx.currency,
                )
                delta = -_leg_delta_for_requester(
                    tx.kind,
                    tx.payer_id,
                    tx.recipient_id,
                    tx.amount_cents,
                    proposal.requester_id,
                )
                lines.append(
                    _balance_preview_line(
                        before_cents,
                        before_cents + delta,
                        other_label=other_label,
                        currency=tx.currency,
                    )
                )
            description = "\n".join(lines)
        else:
            description = f"Void transaction `#{proposal.transaction_id}`"

        embed = discord.Embed(
            title=_proposal_title(proposal),
            description=description,
            color=discord.Color.gold(),
        )
        if proposal.void_reason:
            embed.add_field(name="Reason", value=proposal.void_reason, inline=False)

    embed.add_field(
        name="Expires",
        value=f"<t:{expires_unix}:R>",
        inline=True,
    )
    embed.set_footer(
        text=f"Only {proposal.requester_label} can confirm • Trust-based logging"
    )
    return embed


def build_confirmed_embed(
    proposal: IouProposal,
    service: IouService,
    transactions: Sequence[IouTransaction],
) -> discord.Embed:
    if proposal.action in {"expense", "settlement"}:
        lines: list[str] = []
        for tx in transactions:
            ts = iso_to_unix(tx.created_at)
            other_id = (
                tx.recipient_id
                if tx.payer_id == proposal.requester_id
                else tx.payer_id
            )
            other_label = resolve_user_label(other_id, store=service.store)
            net_cents = service.store.get_pairwise_balance_cents(
                proposal.requester_id,
                other_id,
                tx.currency,
            )
            amount_text = format_cents(tx.amount_cents, tx.currency)
            verb = "paid for" if tx.kind == "expense" else "paid back"
            bal_text = format_balance_summary(
                net_cents,
                other_label=other_label,
                currency=tx.currency,
            )
            lines.append(
                f"• `#{tx.id}` <@{tx.payer_id}> {verb} <@{tx.recipient_id}> "
                f"**{amount_text}** (<t:{ts}:f>)\n  Current balance: **{bal_text}**"
            )
        embed = discord.Embed(
            title=_confirmed_title(proposal),
            description="\n".join(lines),
            color=discord.Color.green(),
        )
        if proposal.note:
            embed.add_field(name="Note", value=proposal.note, inline=False)
    else:
        tx = transactions[0] if transactions else proposal.void_target
        if tx is not None:
            ts = iso_to_unix(tx.voided_at or tx.created_at)
            amount_text = format_cents(tx.amount_cents, tx.currency)
            verb = "paid for" if tx.kind == "expense" else "paid back"
            lines = [
                f"`#{tx.id}` <@{tx.payer_id}> {verb} <@{tx.recipient_id}> "
                f"**{amount_text}** was voided (<t:{ts}:f>).",
            ]
            if proposal.requester_id in {tx.payer_id, tx.recipient_id}:
                other_id = (
                    tx.recipient_id
                    if tx.payer_id == proposal.requester_id
                    else tx.payer_id
                )
                other_label = resolve_user_label(other_id, store=service.store)
                net_cents = service.store.get_pairwise_balance_cents(
                    proposal.requester_id,
                    other_id,
                    tx.currency,
                )
                bal_text = format_balance_summary(
                    net_cents,
                    other_label=other_label,
                    currency=tx.currency,
                )
                lines.append(f"Current balance: **{bal_text}**")
            description = "\n".join(lines)
        else:
            description = f"Transaction `#{proposal.transaction_id}` voided."
        embed = discord.Embed(
            title=_confirmed_title(proposal),
            description=description,
            color=discord.Color.green(),
        )
        if proposal.void_reason:
            embed.add_field(name="Reason", value=proposal.void_reason, inline=False)

    embed.set_footer(text=f"Confirmed by {proposal.requester_label}")
    return embed


def _compact_summary(proposal: IouProposal) -> str:
    if proposal.action in {"expense", "settlement"} and proposal.legs:
        parts = []
        for leg in proposal.legs:
            verb = "paid for" if proposal.action == "expense" else "paid back"
            parts.append(
                f"<@{leg.payer_id}> {verb} <@{leg.recipient_id}> "
                f"{format_cents(leg.amount_cents, leg.currency)}"
            )
        summary = "; ".join(parts)
        if proposal.note:
            summary += f" — {proposal.note}"
        return summary
    if proposal.transaction_id is not None:
        return f"Void transaction `#{proposal.transaction_id}`"
    return "Proposal"


def build_cancelled_embed(proposal: IouProposal) -> discord.Embed:
    embed = discord.Embed(
        title="❌ Proposal Cancelled",
        description=_compact_summary(proposal),
        color=discord.Color.light_grey(),
    )
    embed.set_footer(text=f"Cancelled by {proposal.requester_label}")
    return embed


def build_expired_embed(proposal: IouProposal) -> discord.Embed:
    embed = discord.Embed(
        title="⏱️ Proposal Expired",
        description=_compact_summary(proposal),
        color=discord.Color.dark_grey(),
    )
    embed.set_footer(text="Expired after 24 hours without confirmation")
    return embed


class IouProposalView(discord.ui.View):
    """Interactive Confirm / Cancel view for an in-memory IOU proposal."""

    def __init__(self, proposal: IouProposal, service: IouService) -> None:
        super().__init__(timeout=float(service.proposal_ttl_seconds))
        self.proposal = proposal
        self.service = service
        self.message: discord.Message | None = None

    def _disable_all(self) -> None:
        for item in self.children:
            if hasattr(item, "disabled"):
                item.disabled = True

    @discord.ui.button(label="Confirm", style=discord.ButtonStyle.success)
    async def confirm_button(
        self,
        interaction: discord.Interaction,
        button: discord.ui.Button,
    ) -> None:
        if interaction.user.id != self.proposal.requester_id:
            await interaction.response.send_message(
                "Only the person who requested this can confirm it.",
                ephemeral=True,
            )
            return

        try:
            transactions = self.service.confirm_proposal(
                self.proposal,
                actor_id=interaction.user.id,
            )
        except PermissionError as error:
            await interaction.response.send_message(str(error), ephemeral=True)
            return
        except IouError as error:
            self._disable_all()
            self.stop()
            if self.proposal.status == "expired":
                await interaction.response.edit_message(
                    embed=build_expired_embed(self.proposal),
                    view=self,
                )
            elif self.proposal.status == "cancelled":
                await interaction.response.edit_message(
                    embed=build_cancelled_embed(self.proposal),
                    view=self,
                )
            else:
                await interaction.response.edit_message(view=self)
                await interaction.followup.send(str(error), ephemeral=True)
            return

        self._disable_all()
        self.stop()
        await interaction.response.edit_message(
            embed=build_confirmed_embed(self.proposal, self.service, transactions),
            view=self,
        )

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.danger)
    async def cancel_button(
        self,
        interaction: discord.Interaction,
        button: discord.ui.Button,
    ) -> None:
        if interaction.user.id != self.proposal.requester_id:
            await interaction.response.send_message(
                "Only the person who requested this can cancel it.",
                ephemeral=True,
            )
            return

        try:
            self.service.cancel_proposal(
                self.proposal,
                actor_id=interaction.user.id,
            )
        except PermissionError as error:
            await interaction.response.send_message(str(error), ephemeral=True)
            return
        except IouError as error:
            self._disable_all()
            self.stop()
            await interaction.response.edit_message(view=self)
            await interaction.followup.send(str(error), ephemeral=True)
            return

        self._disable_all()
        self.stop()
        await interaction.response.edit_message(
            embed=build_cancelled_embed(self.proposal),
            view=self,
        )

    async def on_timeout(self) -> None:
        if not self.service.expire_proposal(self.proposal):
            return
        self._disable_all()
        if self.message is not None:
            try:
                await self.message.edit(
                    embed=build_expired_embed(self.proposal),
                    view=self,
                )
            except Exception:
                pass
