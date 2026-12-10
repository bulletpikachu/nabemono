import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from src import bot, response
from src.iou.models import IouError, ProposalLeg
from src.iou.service import IouService
from src.iou.store import IouStore
from src.iou.views import IouProposalView, build_proposal_embed
from src.message_index import MessageIndexStore
from src.tools import execute_tool_call


def _make_interaction(user_id: int):
    return SimpleNamespace(
        user=SimpleNamespace(id=user_id, display_name=f"user{user_id}", bot=False),
        response=SimpleNamespace(
            send_message=AsyncMock(),
            edit_message=AsyncMock(),
        ),
        followup=SimpleNamespace(send=AsyncMock()),
    )


class _FakeTyping:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class IouProposalAndViewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.store = IouStore(Path(self.tmpdir.name) / "iou.sqlite3")
        self.clock = [datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)]
        self.service = IouService(
            self.store,
            now_fn=lambda: self.clock[0],
        )

    def _make_expense_proposal(self, requester_id=1):
        return self.service.create_expense_proposal(
            requester_id=requester_id,
            requester_label="alice",
            legs=[
                ProposalLeg(
                    payer_id=requester_id,
                    recipient_id=2,
                    amount_cents=1500,
                    currency="USD",
                    payer_label="alice",
                    recipient_label="bob",
                ),
                ProposalLeg(
                    payer_id=requester_id,
                    recipient_id=3,
                    amount_cents=1500,
                    currency="USD",
                    payer_label="alice",
                    recipient_label="carol",
                ),
            ],
            note="hotpot",
        )

    async def test_view_has_1_day_timeout_and_only_confirm_cancel_buttons(self):
        proposal = self._make_expense_proposal()
        view = IouProposalView(proposal, self.service)
        self.addCleanup(view.stop)

        self.assertEqual(86400.0, view.timeout)
        labels = [child.label for child in view.children]
        self.assertEqual(["Confirm", "Cancel"], labels)

        embed = build_proposal_embed(proposal, self.service)
        self.assertEqual("IOU Split Proposal", embed.title)
        self.assertIn("$30.00", embed.description)
        self.assertIn("bob owes you $15.00", embed.description)

    async def test_confirm_button_executes_once_and_blocks_wrong_user(self):
        proposal = self._make_expense_proposal(requester_id=1)
        view = IouProposalView(proposal, self.service)
        self.addCleanup(view.stop)

        # Wrong user cannot confirm or cancel
        other_interaction = _make_interaction(user_id=2)
        await view.confirm_button.callback(other_interaction)
        other_interaction.response.send_message.assert_awaited_once()
        self.assertTrue(other_interaction.response.send_message.await_args.kwargs["ephemeral"])
        self.assertEqual("pending", proposal.status)
        self.assertEqual([], self.service.list_history(1))

        # Requester confirms
        owner_interaction = _make_interaction(user_id=1)
        await view.confirm_button.callback(owner_interaction)
        self.assertEqual("confirmed", proposal.status)
        self.assertEqual(2, len(proposal.executed_transactions))
        self.assertEqual(1500, self.store.get_pairwise_balance_cents(1, 2, "USD"))
        self.assertEqual(1500, self.store.get_pairwise_balance_cents(1, 3, "USD"))

        owner_interaction.response.edit_message.assert_awaited_once()
        edit_kwargs = owner_interaction.response.edit_message.await_args.kwargs
        self.assertEqual("✅ IOUs Recorded", edit_kwargs["embed"].title)
        self.assertTrue(all(c.disabled for c in view.children))

        # Cannot confirm twice
        with self.assertRaises(IouError):
            self.service.confirm_proposal(proposal, actor_id=1)

    async def test_cancel_button_writes_nothing_and_updates_embed(self):
        proposal = self._make_expense_proposal(requester_id=1)
        view = IouProposalView(proposal, self.service)
        self.addCleanup(view.stop)

        other_interaction = _make_interaction(user_id=9)
        await view.cancel_button.callback(other_interaction)
        other_interaction.response.send_message.assert_awaited_once()
        self.assertEqual("pending", proposal.status)

        owner_interaction = _make_interaction(user_id=1)
        await view.cancel_button.callback(owner_interaction)
        self.assertEqual("cancelled", proposal.status)
        self.assertEqual([], self.service.list_history(1))
        edit_kwargs = owner_interaction.response.edit_message.await_args.kwargs
        self.assertEqual("❌ Proposal Cancelled", edit_kwargs["embed"].title)
        self.assertTrue(all(c.disabled for c in view.children))

    async def test_expiration_after_1_day_blocks_confirm_and_timeout_edits_message(self):
        proposal = self._make_expense_proposal(requester_id=1)
        view = IouProposalView(proposal, self.service)
        self.addCleanup(view.stop)

        # Advance past 1 day (86400s)
        self.clock[0] = self.clock[0] + timedelta(days=1, seconds=1)
        owner_interaction = _make_interaction(user_id=1)
        await view.confirm_button.callback(owner_interaction)

        self.assertEqual("expired", proposal.status)
        self.assertEqual([], self.service.list_history(1))
        edit_kwargs = owner_interaction.response.edit_message.await_args.kwargs
        self.assertEqual("⏱️ Proposal Expired", edit_kwargs["embed"].title)
        self.assertTrue(all(c.disabled for c in view.children))

        # Also test on_timeout() editing view.message
        proposal2 = self._make_expense_proposal(requester_id=1)
        view2 = IouProposalView(proposal2, self.service)
        self.addCleanup(view2.stop)
        view2.message = SimpleNamespace(edit=AsyncMock())
        await view2.on_timeout()
        self.assertEqual("expired", proposal2.status)
        view2.message.edit.assert_awaited_once()
        self.assertEqual(
            "⏱️ Proposal Expired",
            view2.message.edit.await_args.kwargs["embed"].title,
        )


class IouToolsAndAttachmentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.store = IouStore(Path(self.tmpdir.name) / "iou.sqlite3")
        self.service = IouService(self.store)
        self.msg_index = MessageIndexStore(Path(self.tmpdir.name) / "index.sqlite3")

        self.alice = SimpleNamespace(id=1, name="alice", display_name="Alice", global_name="Alice", bot=False)
        self.bob = SimpleNamespace(id=2, name="bob", display_name="Bob", global_name="Bob", bot=False)
        self.carol = SimpleNamespace(id=3, name="carol", display_name="Carol", global_name="Carol", bot=False)
        self.bot_user = SimpleNamespace(id=99, name="nabemono", display_name="nabemono", global_name="nabemono", bot=True)

        self.guild = SimpleNamespace(
            id=50,
            members=[self.alice, self.bob, self.carol, self.bot_user],
            get_member=lambda uid: {1: self.alice, 2: self.bob, 3: self.carol, 99: self.bot_user}.get(uid),
        )
        self.message = SimpleNamespace(
            id=1000,
            author=self.alice,
            mentions=[self.bob],
            guild=self.guild,
            channel=SimpleNamespace(id=20),
        )

    async def test_iou_propose_attaches_card_without_writing_and_split_works(self):
        bucket = []
        token = response._active_reply_attachments.set(bucket)
        try:
            with (
                patch("src.tools.iou.iou_service", self.service),
                patch("src.iou.resolve.message_index", self.msg_index),
            ):
                raw = await execute_tool_call(
                    self.message,
                    SimpleNamespace(
                        name="iou_propose",
                        arguments={
                            "action": "expense",
                            "amount": 30,
                            "split_with": ["Alice", "Bob", "Carol"],
                            "include_payer": True,
                            "note": "dinner",
                        },
                    ),
                )
        finally:
            response._active_reply_attachments.reset(token)

        payload = json.loads(raw)
        self.assertEqual("proposed", payload["status"])
        self.assertTrue(payload["attached_to_reply"])
        self.assertEqual(2, len(payload["legs"]))
        self.assertEqual([1000, 1000], [leg["amount_cents"] for leg in payload["legs"]])

        # Ledger is untouched before Confirm click
        self.assertEqual([], self.service.list_history(1))
        self.assertEqual(1, len(bucket))
        att = bucket[0]
        self.addCleanup(att.view.stop)
        self.assertIsInstance(att.view, IouProposalView)

        # Confirming via the attached view records the transactions
        await att.view.confirm_button.callback(_make_interaction(1))
        self.assertEqual(1000, self.store.get_pairwise_balance_cents(1, 2, "USD"))
        self.assertEqual(1000, self.store.get_pairwise_balance_cents(1, 3, "USD"))

        with (
            patch("src.tools.iou.iou_service", self.service),
            patch("src.iou.resolve.message_index", self.msg_index),
        ):
            bal_json = json.loads(
                await execute_tool_call(
                    self.message,
                    SimpleNamespace(name="iou_balance", arguments={}),
                )
            )
            hist_json = json.loads(
                await execute_tool_call(
                    self.message,
                    SimpleNamespace(name="iou_history", arguments={"other_user": "Bob"}),
                )
            )

        self.assertEqual(2, bal_json["count"])
        self.assertEqual("$20.00", bal_json["net_totals"]["USD"]["formatted"])
        self.assertEqual(1, hist_json["count"])
        self.assertEqual("dinner", hist_json["transactions"][0]["note"])
        self.assertTrue(hist_json["transactions"][0]["created_at"])

    async def test_iou_propose_settlement_and_void_flows(self):
        tx = self.service.record_expense(
            actor_id=1,
            payer_id=1,
            recipient_id=2,
            amount_cents=2500,
            note="tickets",
        )
        bucket = []
        token = response._active_reply_attachments.set(bucket)
        try:
            with (
                patch("src.tools.iou.iou_service", self.service),
                patch("src.iou.resolve.message_index", self.msg_index),
            ):
                settle_raw = await execute_tool_call(
                    self.message,
                    SimpleNamespace(
                        name="iou_propose",
                        arguments={
                            "action": "settlement",
                            "other_user": "<@2>",
                            "note": "zelle",
                        },
                    ),
                )
                void_raw = await execute_tool_call(
                    self.message,
                    SimpleNamespace(
                        name="iou_propose",
                        arguments={
                            "action": "void",
                            "transaction_id": tx.id,
                            "note": "typo",
                        },
                    ),
                )
        finally:
            response._active_reply_attachments.reset(token)

        for att in bucket:
            self.addCleanup(att.view.stop)

        settle_payload = json.loads(settle_raw)
        self.assertEqual(2500, settle_payload["legs"][0]["amount_cents"])
        self.assertEqual(2, settle_payload["legs"][0]["payer_id"])
        self.assertEqual(1, settle_payload["legs"][0]["recipient_id"])

        void_payload = json.loads(void_raw)
        self.assertEqual(tx.id, void_payload["transaction_id"])
        self.assertEqual("typo", void_payload["void_reason"])

        # Confirming void voids tx
        await bucket[1].view.confirm_button.callback(_make_interaction(1))
        self.assertEqual(0, self.store.get_pairwise_balance_cents(1, 2, "USD"))

    async def test_ambiguous_username_and_bot_are_rejected(self):
        self.msg_index.upsert_message(
            SimpleNamespace(
                id=1,
                guild=SimpleNamespace(id=50),
                channel=SimpleNamespace(id=20, name="general", parent_id=None),
                author=SimpleNamespace(id=201, name="sam", display_name="Sam", global_name="Sam", bot=False),
                content="hi",
                created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
                edited_at=None,
                attachments=[],
                embeds=[],
                mentions=[],
                reference=None,
                pinned=False,
            )
        )
        self.msg_index.upsert_message(
            SimpleNamespace(
                id=2,
                guild=SimpleNamespace(id=50),
                channel=SimpleNamespace(id=20, name="general", parent_id=None),
                author=SimpleNamespace(id=202, name="sam_k", display_name="Sam", global_name="Sam K", bot=False),
                content="hey",
                created_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
                edited_at=None,
                attachments=[],
                embeds=[],
                mentions=[],
                reference=None,
                pinned=False,
            )
        )

        with (
            patch("src.tools.iou.iou_service", self.service),
            patch("src.iou.resolve.message_index", self.msg_index),
        ):
            with self.assertRaisesRegex(IouError, "multiple users match"):
                await execute_tool_call(
                    self.message,
                    SimpleNamespace(
                        name="iou_propose",
                        arguments={"action": "expense", "other_user": "Sam", "amount": 10},
                    ),
                )
            with self.assertRaisesRegex(IouError, "bot"):
                await execute_tool_call(
                    self.message,
                    SimpleNamespace(
                        name="iou_propose",
                        arguments={"action": "expense", "other_user": "<@99>", "amount": 10},
                    ),
                )

    async def test_bot_send_reply_attaches_embed_and_view_to_final_chunk(self):
        proposal = self.service.create_expense_proposal(
            requester_id=1,
            requester_label="Alice",
            legs=[ProposalLeg(1, 2, 1000, "USD", "Alice", "Bob")],
        )
        embed = build_proposal_embed(proposal, self.service)
        view = IouProposalView(proposal, self.service)
        self.addCleanup(view.stop)

        sent_1 = SimpleNamespace(id=701, created_at=datetime.now(timezone.utc))
        sent_2 = SimpleNamespace(id=702, created_at=datetime.now(timezone.utc))
        channel = SimpleNamespace(
            id=20,
            send=AsyncMock(side_effect=[sent_1, sent_2]),
            typing=MagicMock(return_value=_FakeTyping()),
        )
        req_msg = SimpleNamespace(
            id=500,
            author=self.alice,
            channel=channel,
            created_at=datetime.now(timezone.utc),
        )
        turn = SimpleNamespace(
            owner_message=req_msg,
            anchor_message=req_msg,
            autonomous=False,
            exclude_message_ids=None,
            mark_committed=MagicMock(),
        )

        analytics = {
            "model": "gemini-test",
            "input_tokens": 1,
            "output_tokens": 1,
            "thought_tokens": 0,
            "tool_tokens": 0,
            "total_tokens": 2,
            "tool_steps": 1,
            "thought_signatures": [],
            "tool_results": [],
            "interim_messages": [],
            "reply_attachments": [response.ReplyAttachment(embed=embed, view=view)],
        }

        with (
            patch.object(bot, "get_response", new=AsyncMock(return_value=(["part 1", "confirm below"], analytics))),
            patch.object(bot, "_has_newer_messages", return_value=False),
            patch.object(bot, "_store_response_analytics"),
        ):
            await bot._send_reply(turn)

        self.assertEqual(2, channel.send.await_count)
        self.assertEqual({}, channel.send.await_args_list[0].kwargs)
        self.assertEqual({"embed": embed, "view": view}, channel.send.await_args_list[1].kwargs)
        self.assertIs(sent_2, view.message)


if __name__ == "__main__":
    unittest.main()
