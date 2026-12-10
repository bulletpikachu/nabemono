import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
from discord.ext import commands

from src.iou.commands import register_iou_commands
from src.iou.service import IouService
from src.iou.store import IouStore


def _make_interaction(user_id=1, username="alice", guild_id=50, channel_id=20):
    return SimpleNamespace(
        user=SimpleNamespace(id=user_id, display_name=username, name=username, bot=False),
        guild=SimpleNamespace(id=guild_id, get_member=lambda uid: None),
        channel=SimpleNamespace(id=channel_id),
        response=SimpleNamespace(send_message=AsyncMock()),
    )


class IouCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.store = IouStore(Path(self.tmpdir.name) / "iou.sqlite3")
        self.service = IouService(self.store)
        self.bot = commands.Bot(command_prefix="!", intents=discord.Intents.none())
        self.group = register_iou_commands(self.bot, service=self.service)

    def test_registers_iou_command_group(self):
        self.assertEqual(
            {"add", "balance", "history", "settle", "void"},
            {command.name for command in self.group.commands},
        )
        self.assertIs(self.bot.tree.get_command("iou"), self.group)

    async def test_add_balance_history_settle_and_void_commands(self):
        alice_interaction = _make_interaction(1, "alice")
        bob = SimpleNamespace(id=2, display_name="bob", name="bob", bot=False)

        # /iou add
        await self.group.get_command("add").callback(
            alice_interaction,
            user=bob,
            amount=25.0,
            note="dinner",
        )
        alice_interaction.response.send_message.assert_awaited_once()
        add_kwargs = alice_interaction.response.send_message.await_args.kwargs
        self.assertFalse(add_kwargs["ephemeral"])
        self.assertEqual("✅ IOU Recorded", add_kwargs["embed"].title)
        self.assertEqual(2500, self.store.get_pairwise_balance_cents(1, 2, "USD"))

        # /iou balance (defaults to ephemeral=True)
        bal_interaction = _make_interaction(1, "alice")
        await self.group.get_command("balance").callback(bal_interaction)
        bal_kwargs = bal_interaction.response.send_message.await_args.kwargs
        self.assertTrue(bal_kwargs["ephemeral"])
        self.assertIn("bob owes you $25.00", bal_kwargs["embed"].description)

        # /iou history (defaults to ephemeral=True)
        hist_interaction = _make_interaction(1, "alice")
        await self.group.get_command("history").callback(hist_interaction)
        hist_kwargs = hist_interaction.response.send_message.await_args.kwargs
        self.assertTrue(hist_kwargs["ephemeral"])
        self.assertIn("dinner", hist_kwargs["embed"].description)

        # /iou settle (auto full settle)
        settle_interaction = _make_interaction(1, "alice")
        await self.group.get_command("settle").callback(
            settle_interaction,
            user=bob,
            note="venmo",
        )
        settle_kwargs = settle_interaction.response.send_message.await_args.kwargs
        self.assertEqual("✅ Settlement Recorded", settle_kwargs["embed"].title)
        self.assertEqual(0, self.store.get_pairwise_balance_cents(1, 2, "USD"))

        # /iou void on transaction #1 restores balance
        void_interaction = _make_interaction(1, "alice")
        await self.group.get_command("void").callback(
            void_interaction,
            transaction_id=1,
            reason="mistake",
        )
        void_kwargs = void_interaction.response.send_message.await_args.kwargs
        self.assertEqual("✅ Transaction Voided", void_kwargs["embed"].title)
        self.assertEqual(-2500, self.store.get_pairwise_balance_cents(1, 2, "USD"))

    async def test_commands_reject_self_bot_and_unauthorized_void_ephemerally(self):
        alice = SimpleNamespace(id=1, display_name="alice", name="alice", bot=False)
        bot_target = SimpleNamespace(id=99, display_name="bot", name="bot", bot=True)

        i1 = _make_interaction(1, "alice")
        await self.group.get_command("add").callback(i1, user=alice, amount=10.0)
        self.assertTrue(i1.response.send_message.await_args.kwargs["ephemeral"])

        i2 = _make_interaction(1, "alice")
        await self.group.get_command("add").callback(i2, user=bot_target, amount=10.0)
        self.assertTrue(i2.response.send_message.await_args.kwargs["ephemeral"])

        self.service.record_expense(
            actor_id=1,
            payer_id=1,
            recipient_id=2,
            amount_cents=1000,
        )
        outsider = _make_interaction(999, "outsider")
        await self.group.get_command("void").callback(outsider, transaction_id=1)
        self.assertTrue(outsider.response.send_message.await_args.kwargs["ephemeral"])
        self.assertIn("cannot void", outsider.response.send_message.await_args.args[0])


if __name__ == "__main__":
    unittest.main()
