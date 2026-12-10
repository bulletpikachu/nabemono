import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from src.iou.models import (
    IouError,
    format_balance_summary,
    format_cents,
    normalize_currency,
    normalize_note,
    parse_amount_cents,
    split_amount_cents,
)
from src.iou.service import IouService
from src.iou.store import IouStore


class AmountAndFormattingTests(unittest.TestCase):
    def test_parse_amount_cents_valid_inputs(self):
        self.assertEqual(1250, parse_amount_cents("12.50"))
        self.assertEqual(1250, parse_amount_cents("$12.50"))
        self.assertEqual(125000, parse_amount_cents("1,250.00"))
        self.assertEqual(1250, parse_amount_cents(12.5))
        self.assertEqual(2000, parse_amount_cents(20))
        self.assertEqual(99, parse_amount_cents(Decimal("0.99")))

    def test_parse_amount_cents_rejects_invalid_inputs(self):
        for bad in (None, True, False, 0, -5, "0", "-1.00", "abc", 12.345, "12.345", 1_000_001):
            with self.subTest(bad=bad):
                with self.assertRaises(IouError):
                    parse_amount_cents(bad)

    def test_format_cents_and_summary(self):
        self.assertEqual("$12.50", format_cents(1250))
        self.assertEqual("-$12.50", format_cents(-1250))
        self.assertEqual("12.50 EUR", format_cents(1250, "eur"))
        self.assertEqual(
            "alice owes you $5.00",
            format_balance_summary(500, other_label="alice"),
        )
        self.assertEqual(
            "you owe alice $5.00",
            format_balance_summary(-500, other_label="alice"),
        )
        self.assertEqual(
            "settled up with alice",
            format_balance_summary(0, other_label="alice"),
        )

    def test_split_amount_cents_distributes_remainder(self):
        self.assertEqual([334, 333, 333], split_amount_cents(1000, 3))
        self.assertEqual([500, 500], split_amount_cents(1000, 2))
        with self.assertRaises(IouError):
            split_amount_cents(2, 3)

    def test_normalize_currency_and_note(self):
        self.assertEqual("CAD", normalize_currency("cad"))
        with self.assertRaises(IouError):
            normalize_currency("US")
        self.assertIsNone(normalize_note("   "))
        self.assertEqual("dinner ramen", normalize_note("  dinner   ramen "))
        with self.assertRaises(IouError):
            normalize_note("x" * 201)


class IouStoreAndServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.store = IouStore(Path(self.tmpdir.name) / "iou.sqlite3")
        self.now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
        self.service = IouService(
            self.store,
            now_fn=lambda: self.now,
        )

    def test_expenses_settlements_and_multi_currency_balances(self):
        # User 1 pays $20 for User 2
        tx1 = self.service.record_expense(
            actor_id=1,
            payer_id=1,
            recipient_id=2,
            amount_cents=2000,
            note="ramen",
            user_labels={1: "alice", 2: "bob"},
        )
        self.assertEqual(1, tx1.id)
        self.assertEqual(2000, self.store.get_pairwise_balance_cents(1, 2, "USD"))
        self.assertEqual(-2000, self.store.get_pairwise_balance_cents(2, 1, "USD"))

        # User 3 pays $5 for User 1
        self.service.record_expense(
            actor_id=1,
            payer_id=3,
            recipient_id=1,
            amount_cents=500,
            note="coffee",
        )
        # User 1 also has an EUR IOU with User 2
        self.service.record_expense(
            actor_id=1,
            payer_id=1,
            recipient_id=2,
            amount_cents=1500,
            currency="EUR",
            note="museum",
        )

        balances = self.service.get_balances(1)
        self.assertEqual(
            {(2, "USD", 2000), (2, "EUR", 1500), (3, "USD", -500)},
            {(b.other_user_id, b.currency, b.net_cents) for b in balances},
        )

        # Partial settlement from User 2 -> User 1 ($7.50)
        tx_settle = self.service.record_settlement(
            actor_id=1,
            other_user_id=2,
            amount_cents=750,
            currency="USD",
            note="venmo",
        )
        self.assertEqual("settlement", tx_settle.kind)
        self.assertEqual(2, tx_settle.payer_id)
        self.assertEqual(1, tx_settle.recipient_id)
        self.assertEqual(1250, self.store.get_pairwise_balance_cents(1, 2, "USD"))

        # Full auto-settlement settles remaining $12.50
        tx_full = self.service.record_settlement(
            actor_id=1,
            other_user_id=2,
            currency="USD",
        )
        self.assertEqual(1250, tx_full.amount_cents)
        self.assertEqual(0, self.store.get_pairwise_balance_cents(1, 2, "USD"))

        # Settling again in USD when already 0 raises IouError
        with self.assertRaises(IouError):
            self.service.record_settlement(actor_id=1, other_user_id=2, currency="USD")

    def test_voiding_updates_balance_and_enforces_permissions(self):
        tx = self.service.record_expense(
            actor_id=1,
            payer_id=1,
            recipient_id=2,
            amount_cents=3000,
            note="tickets",
        )
        self.assertEqual(3000, self.store.get_pairwise_balance_cents(1, 2, "USD"))

        # Unrelated user 99 cannot void
        with self.assertRaises(PermissionError):
            self.service.void_transaction(actor_id=99, transaction_id=tx.id)

        # Counterparty 2 can void (trust-based)
        voided = self.service.void_transaction(
            actor_id=2,
            transaction_id=tx.id,
            reason="duplicate",
        )
        self.assertTrue(voided.is_voided)
        self.assertEqual(2, voided.voided_by)
        self.assertEqual("duplicate", voided.void_reason)
        self.assertEqual(0, self.store.get_pairwise_balance_cents(1, 2, "USD"))

        # Double void rejected
        with self.assertRaises(IouError):
            self.service.void_transaction(actor_id=1, transaction_id=tx.id)

        # Hidden by default, visible with include_voided=True
        self.assertEqual([], self.service.list_history(1))
        history_all = self.service.list_history(1, include_voided=True)
        self.assertEqual(1, len(history_all))
        self.assertTrue(history_all[0].is_voided)

    def test_rejects_self_transaction_and_third_party_expense(self):
        with self.assertRaises(IouError):
            self.service.record_expense(
                actor_id=1,
                payer_id=1,
                recipient_id=1,
                amount_cents=100,
            )
        with self.assertRaises(PermissionError):
            self.service.record_expense(
                actor_id=1,
                payer_id=2,
                recipient_id=3,
                amount_cents=100,
            )

    def test_atomic_batch_and_user_labels(self):
        txs = self.store.record_batch(
            [
                {
                    "kind": "expense",
                    "payer_id": 1,
                    "recipient_id": 2,
                    "amount_cents": 1000,
                    "created_by": 1,
                    "note": "pizza",
                },
                {
                    "kind": "expense",
                    "payer_id": 1,
                    "recipient_id": 3,
                    "amount_cents": 1000,
                    "created_by": 1,
                    "note": "pizza",
                },
            ],
            batch_id="batch1",
        )
        self.assertEqual(2, len(txs))
        self.assertEqual("batch1", txs[0].batch_id)
        self.assertEqual("batch1", txs[1].batch_id)

        self.store.upsert_user_labels({1: "Alice", 2: "Bob"})
        self.assertEqual("Alice", self.store.get_user_label(1))
        self.assertEqual({1: "Alice", 2: "Bob"}, self.store.get_user_labels([1, 2, 999]))


if __name__ == "__main__":
    unittest.main()
