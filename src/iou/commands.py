from __future__ import annotations

import logging
from typing import Literal

import discord
from discord import app_commands
from discord.ext import commands

from src.config import IOU_DEFAULT_CURRENCY
from src.iou.models import (
    IouError,
    format_balance_summary,
    format_cents,
    iso_to_unix,
    parse_amount_cents,
)
from src.iou.resolve import display_label, resolve_user_label
from src.iou.service import IouService, iou_service


logger = logging.getLogger(__name__)


def _guild_id_from(interaction: discord.Interaction) -> int | None:
    return getattr(getattr(interaction, "guild", None), "id", None) or getattr(
        interaction, "guild_id", None
    )


def _channel_id_from(interaction: discord.Interaction) -> int | None:
    return getattr(getattr(interaction, "channel", None), "id", None) or getattr(
        interaction, "channel_id", None
    )


def register_iou_commands(
    bot: commands.Bot,
    service: IouService = iou_service,
) -> app_commands.Group:
    iou_group = app_commands.Group(
        name="iou",
        description="Track IOUs, settlements, balances, and history",
    )

    @iou_group.command(name="add", description="Record an IOU with another user")
    @app_commands.describe(
        user="The other person involved",
        amount="Amount (e.g. 12.50)",
        note="Optional description (e.g. ramen dinner)",
        direction="Who paid for whom (default: they owe me)",
        currency=f"3-letter currency code (default: {IOU_DEFAULT_CURRENCY})",
        private="Only show this reply to you (default: false)",
    )
    @app_commands.choices(
        direction=[
            app_commands.Choice(name="They owe me (I paid)", value="they_owe_me"),
            app_commands.Choice(name="I owe them (they paid)", value="i_owe_them"),
        ]
    )
    async def add(
        interaction: discord.Interaction,
        user: discord.User,
        amount: float,
        note: str | None = None,
        direction: str = "they_owe_me",
        currency: str = IOU_DEFAULT_CURRENCY,
        private: bool = False,
    ) -> None:
        try:
            if user.id == interaction.user.id:
                raise IouError("you cannot record an IOU with yourself")
            if getattr(user, "bot", False):
                raise IouError("you can't record an IOU with a bot")

            amount_cents = parse_amount_cents(amount)
            if direction == "they_owe_me":
                payer_id = interaction.user.id
                recipient_id = user.id
            elif direction == "i_owe_them":
                payer_id = user.id
                recipient_id = interaction.user.id
            else:
                raise IouError(f"invalid direction: {direction!r}")

            actor_label = display_label(interaction.user)
            other_label = display_label(user)
            tx = service.record_expense(
                actor_id=interaction.user.id,
                payer_id=payer_id,
                recipient_id=recipient_id,
                amount_cents=amount_cents,
                currency=currency,
                note=note,
                guild_id=_guild_id_from(interaction),
                channel_id=_channel_id_from(interaction),
                user_labels={
                    interaction.user.id: actor_label,
                    user.id: other_label,
                },
            )
            net_cents = service.store.get_pairwise_balance_cents(
                interaction.user.id,
                user.id,
                tx.currency,
            )
            ts = iso_to_unix(tx.created_at)
            bal_text = format_balance_summary(
                net_cents,
                other_label=other_label,
                currency=tx.currency,
            )
            embed = discord.Embed(
                title="✅ IOU Recorded",
                description=(
                    f"`#{tx.id}` <@{tx.payer_id}> paid **{format_cents(tx.amount_cents, tx.currency)}** "
                    f"for <@{tx.recipient_id}> (<t:{ts}:f>)\n"
                    f"Current balance: **{bal_text}**"
                ),
                color=discord.Color.green(),
            )
            if tx.note:
                embed.add_field(name="Note", value=tx.note, inline=False)
            await interaction.response.send_message(embed=embed, ephemeral=private)
        except (IouError, PermissionError) as error:
            await interaction.response.send_message(str(error), ephemeral=True)
        except Exception:
            logger.exception("IOU add command failed")
            await interaction.response.send_message(
                "Could not record that IOU right now.",
                ephemeral=True,
            )

    @iou_group.command(name="settle", description="Record a repayment/settlement with a user")
    @app_commands.describe(
        user="The person you are settling with",
        amount="Optional amount; omit to settle the full balance",
        note="Optional note (e.g. Venmo)",
        direction="Who paid whom (default: auto from current balance)",
        currency=f"3-letter currency code (default: {IOU_DEFAULT_CURRENCY})",
        private="Only show this reply to you (default: false)",
    )
    @app_commands.choices(
        direction=[
            app_commands.Choice(name="Auto (from balance)", value="auto"),
            app_commands.Choice(name="I paid them", value="me"),
            app_commands.Choice(name="They paid me", value="other"),
        ]
    )
    async def settle(
        interaction: discord.Interaction,
        user: discord.User,
        amount: float | None = None,
        note: str | None = None,
        direction: Literal["auto", "me", "other"] = "auto",
        currency: str = IOU_DEFAULT_CURRENCY,
        private: bool = False,
    ) -> None:
        try:
            if user.id == interaction.user.id:
                raise IouError("you cannot settle an IOU with yourself")
            if getattr(user, "bot", False):
                raise IouError("you can't record an IOU with a bot")

            amount_cents = parse_amount_cents(amount) if amount is not None else None
            actor_label = display_label(interaction.user)
            other_label = display_label(user)
            tx = service.record_settlement(
                actor_id=interaction.user.id,
                other_user_id=user.id,
                amount_cents=amount_cents,
                who_paid=direction,
                currency=currency,
                note=note,
                guild_id=_guild_id_from(interaction),
                channel_id=_channel_id_from(interaction),
                user_labels={
                    interaction.user.id: actor_label,
                    user.id: other_label,
                },
            )
            net_cents = service.store.get_pairwise_balance_cents(
                interaction.user.id,
                user.id,
                tx.currency,
            )
            ts = iso_to_unix(tx.created_at)
            bal_text = format_balance_summary(
                net_cents,
                other_label=other_label,
                currency=tx.currency,
            )
            embed = discord.Embed(
                title="✅ Settlement Recorded",
                description=(
                    f"`#{tx.id}` <@{tx.payer_id}> paid **{format_cents(tx.amount_cents, tx.currency)}** "
                    f"back to <@{tx.recipient_id}> (<t:{ts}:f>)\n"
                    f"Current balance: **{bal_text}**"
                ),
                color=discord.Color.green(),
            )
            if tx.note:
                embed.add_field(name="Note", value=tx.note, inline=False)
            await interaction.response.send_message(embed=embed, ephemeral=private)
        except (IouError, PermissionError) as error:
            await interaction.response.send_message(str(error), ephemeral=True)
        except Exception:
            logger.exception("IOU settle command failed")
            await interaction.response.send_message(
                "Could not record that settlement right now.",
                ephemeral=True,
            )

    @iou_group.command(name="balance", description="Check your IOU balances")
    @app_commands.describe(
        user="Optional user to check balance with",
        currency="Optional 3-letter currency filter",
        private="Only show this reply to you (default: true)",
    )
    async def balance(
        interaction: discord.Interaction,
        user: discord.User | None = None,
        currency: str | None = None,
        private: bool = True,
    ) -> None:
        try:
            if user is not None and user.id == interaction.user.id:
                raise IouError("you don't have an IOU balance with yourself")

            balances = service.get_balances(
                interaction.user.id,
                other_user_id=user.id if user is not None else None,
                currency=currency,
            )
            if not balances:
                zero_text = format_cents(0, currency or service.default_currency)
                description = (
                    f"Your balance with {display_label(user)} is **{zero_text}**."
                    if user is not None
                    else f"All balances are **{zero_text}**."
                )
                embed = discord.Embed(
                    title="IOU Balances",
                    description=description,
                    color=discord.Color.blurple(),
                )
                await interaction.response.send_message(embed=embed, ephemeral=private)
                return

            lines: list[str] = []
            for bal in balances:
                other_label = (
                    display_label(user)
                    if user is not None and user.id == bal.other_user_id
                    else resolve_user_label(
                        bal.other_user_id,
                        guild=getattr(interaction, "guild", None),
                        store=service.store,
                    )
                )
                summary = format_balance_summary(
                    bal.net_cents,
                    other_label=other_label,
                    currency=bal.currency,
                )
                lines.append(f"• <@{bal.other_user_id}> — {summary}")

            embed = discord.Embed(
                title="IOU Balances",
                description="\n".join(lines),
                color=discord.Color.blurple(),
            )
            await interaction.response.send_message(embed=embed, ephemeral=private)
        except (IouError, PermissionError) as error:
            await interaction.response.send_message(str(error), ephemeral=True)
        except Exception:
            logger.exception("IOU balance command failed")
            await interaction.response.send_message(
                "Could not load balances right now.",
                ephemeral=True,
            )

    @iou_group.command(name="history", description="View your recent IOU transactions")
    @app_commands.describe(
        user="Optional user to filter history with",
        limit="Number of transactions to show (1-25, default 10)",
        include_voided="Include voided transactions (default: false)",
        private="Only show this reply to you (default: true)",
    )
    async def history(
        interaction: discord.Interaction,
        user: discord.User | None = None,
        limit: app_commands.Range[int, 1, 25] = 10,
        include_voided: bool = False,
        private: bool = True,
    ) -> None:
        try:
            txs = service.list_history(
                interaction.user.id,
                other_user_id=user.id if user is not None else None,
                include_voided=include_voided,
                limit=int(limit),
            )
            if not txs:
                embed = discord.Embed(
                    title="IOU History",
                    description="No matching transactions found.",
                    color=discord.Color.blurple(),
                )
                await interaction.response.send_message(embed=embed, ephemeral=private)
                return

            lines: list[str] = []
            for tx in txs:
                ts = iso_to_unix(tx.created_at)
                amount_text = format_cents(tx.amount_cents, tx.currency)
                verb = "paid for" if tx.kind == "expense" else "paid back"
                line = (
                    f"• `#{tx.id}` <t:{ts}:f> — "
                    f"<@{tx.payer_id}> {verb} <@{tx.recipient_id}> **{amount_text}**"
                )
                if tx.note:
                    line += f" — {tx.note}"
                if tx.is_voided:
                    void_suffix = (
                        f" *(voided: {tx.void_reason})*"
                        if tx.void_reason
                        else " *(voided)*"
                    )
                    line = f"~~{line[2:]}~~{void_suffix}"
                    line = "• " + line
                lines.append(line)

            description = "\n".join(lines)
            if len(description) > 3900:
                description = description[:3897] + "..."

            embed = discord.Embed(
                title="IOU History",
                description=description,
                color=discord.Color.blurple(),
            )
            await interaction.response.send_message(embed=embed, ephemeral=private)
        except (IouError, PermissionError) as error:
            await interaction.response.send_message(str(error), ephemeral=True)
        except Exception:
            logger.exception("IOU history command failed")
            await interaction.response.send_message(
                "Could not load transaction history right now.",
                ephemeral=True,
            )

    @iou_group.command(name="void", description="Void an IOU transaction by ID")
    @app_commands.describe(
        transaction_id="Transaction ID (e.g. 42)",
        reason="Optional reason for voiding",
        private="Only show this reply to you (default: false)",
    )
    async def void(
        interaction: discord.Interaction,
        transaction_id: app_commands.Range[int, 1, 10_000_000],
        reason: str | None = None,
        private: bool = False,
    ) -> None:
        try:
            tx = service.void_transaction(
                actor_id=interaction.user.id,
                transaction_id=int(transaction_id),
                reason=reason,
            )
            void_ts = iso_to_unix(tx.voided_at or tx.created_at)
            amount_text = format_cents(tx.amount_cents, tx.currency)
            verb = "paid for" if tx.kind == "expense" else "paid back"
            lines = [
                f"`#{tx.id}` <@{tx.payer_id}> {verb} <@{tx.recipient_id}> "
                f"**{amount_text}** was voided (<t:{void_ts}:f>).",
            ]
            if interaction.user.id in {tx.payer_id, tx.recipient_id}:
                other_id = (
                    tx.recipient_id
                    if tx.payer_id == interaction.user.id
                    else tx.payer_id
                )
                other_label = resolve_user_label(
                    other_id,
                    guild=getattr(interaction, "guild", None),
                    store=service.store,
                )
                net_cents = service.store.get_pairwise_balance_cents(
                    interaction.user.id,
                    other_id,
                    tx.currency,
                )
                lines.append(
                    "Current balance: **"
                    + format_balance_summary(
                        net_cents,
                        other_label=other_label,
                        currency=tx.currency,
                    )
                    + "**"
                )
            embed = discord.Embed(
                title="✅ Transaction Voided",
                description="\n".join(lines),
                color=discord.Color.green(),
            )
            if tx.void_reason:
                embed.add_field(name="Reason", value=tx.void_reason, inline=False)
            await interaction.response.send_message(embed=embed, ephemeral=private)
        except (IouError, PermissionError) as error:
            await interaction.response.send_message(str(error), ephemeral=True)
        except Exception:
            logger.exception("IOU void command failed")
            await interaction.response.send_message(
                "Could not void that transaction right now.",
                ephemeral=True,
            )

    bot.tree.add_command(iou_group)
    return iou_group
