from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
from typing import Any

from src.config import IOU_DB_PATH, IOU_DEFAULT_CURRENCY
from src.iou.models import (
    IouError,
    IouTransaction,
    MAX_AMOUNT_CENTS,
    PairBalance,
    VALID_KINDS,
    normalize_currency,
    normalize_note,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(value: datetime | None) -> str:
    dt = value or _utcnow()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


class IouStore:
    """SQLite-backed append-only ledger for IOU transactions and user labels."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or IOU_DB_PATH)
        self._write_lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_db(self) -> None:
        if self._initialized:
            return
        with self._write_lock:
            if self._initialized:
                return
            with closing(self._connect()) as connection, connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS iou_transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        batch_id TEXT,
                        kind TEXT NOT NULL CHECK (kind IN ('expense', 'settlement')),
                        payer_id INTEGER NOT NULL,
                        recipient_id INTEGER NOT NULL CHECK (payer_id != recipient_id),
                        amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
                        currency TEXT NOT NULL DEFAULT 'USD',
                        note TEXT,
                        created_by INTEGER NOT NULL,
                        guild_id INTEGER,
                        channel_id INTEGER,
                        created_at TEXT NOT NULL,
                        voided_at TEXT,
                        voided_by INTEGER,
                        void_reason TEXT
                    );

                    CREATE TABLE IF NOT EXISTS iou_users (
                        user_id INTEGER PRIMARY KEY,
                        label TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_iou_payer_recipient_currency
                        ON iou_transactions(payer_id, recipient_id, currency);
                    CREATE INDEX IF NOT EXISTS idx_iou_recipient_payer_currency
                        ON iou_transactions(recipient_id, payer_id, currency);
                    CREATE INDEX IF NOT EXISTS idx_iou_created_at
                        ON iou_transactions(created_at DESC, id DESC);
                    """
                )
            self._initialized = True

    @staticmethod
    def _row_to_transaction(row: sqlite3.Row) -> IouTransaction:
        return IouTransaction(
            id=int(row["id"]),
            batch_id=row["batch_id"],
            kind=row["kind"],
            payer_id=int(row["payer_id"]),
            recipient_id=int(row["recipient_id"]),
            amount_cents=int(row["amount_cents"]),
            currency=str(row["currency"]),
            note=row["note"],
            created_by=int(row["created_by"]),
            guild_id=int(row["guild_id"]) if row["guild_id"] is not None else None,
            channel_id=int(row["channel_id"]) if row["channel_id"] is not None else None,
            created_at=str(row["created_at"]),
            voided_at=row["voided_at"],
            voided_by=int(row["voided_by"]) if row["voided_by"] is not None else None,
            void_reason=row["void_reason"],
        )

    def upsert_user_label(self, user_id: int, label: str) -> None:
        cleaned = " ".join(str(label or "").strip().split())
        if not cleaned:
            return
        self._ensure_db()
        now_iso = _to_iso(_utcnow())
        with self._write_lock:
            with closing(self._connect()) as connection, connection:
                connection.execute(
                    """
                    INSERT INTO iou_users (user_id, label, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        label = excluded.label,
                        updated_at = excluded.updated_at
                    """,
                    (int(user_id), cleaned[:100], now_iso),
                )

    def upsert_user_labels(self, labels: dict[int, str] | None) -> None:
        if not labels:
            return
        cleaned_items: list[tuple[int, str]] = []
        for uid, label in labels.items():
            cleaned = " ".join(str(label or "").strip().split())
            if cleaned:
                cleaned_items.append((int(uid), cleaned[:100]))
        if not cleaned_items:
            return
        self._ensure_db()
        now_iso = _to_iso(_utcnow())
        with self._write_lock:
            with closing(self._connect()) as connection, connection:
                connection.executemany(
                    """
                    INSERT INTO iou_users (user_id, label, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        label = excluded.label,
                        updated_at = excluded.updated_at
                    """,
                    [(uid, lbl, now_iso) for uid, lbl in cleaned_items],
                )

    def get_user_label(self, user_id: int) -> str | None:
        self._ensure_db()
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT label FROM iou_users WHERE user_id = ?",
                (int(user_id),),
            ).fetchone()
        return str(row["label"]) if row is not None else None

    def get_user_labels(self, user_ids: Iterable[int]) -> dict[int, str]:
        ids = sorted({int(uid) for uid in user_ids})
        if not ids:
            return {}
        self._ensure_db()
        placeholders = ", ".join("?" for _ in ids)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"SELECT user_id, label FROM iou_users WHERE user_id IN ({placeholders})",
                ids,
            ).fetchall()
        return {int(row["user_id"]): str(row["label"]) for row in rows}

    @staticmethod
    def _validate_entry(entry: dict[str, Any]) -> tuple[Any, ...]:
        kind = str(entry.get("kind") or "").strip().lower()
        if kind not in VALID_KINDS:
            raise IouError(f"invalid transaction kind: {kind!r}")
        payer_id = int(entry["payer_id"])
        recipient_id = int(entry["recipient_id"])
        if payer_id == recipient_id:
            raise IouError("payer and recipient cannot be the same user")
        amount_cents = int(entry["amount_cents"])
        if amount_cents <= 0 or amount_cents > MAX_AMOUNT_CENTS:
            raise IouError("amount_cents must be a positive integer within limits")
        created_by = int(entry["created_by"])
        currency = normalize_currency(entry.get("currency"), default=IOU_DEFAULT_CURRENCY)
        note = normalize_note(entry.get("note"))
        guild_id = int(entry["guild_id"]) if entry.get("guild_id") is not None else None
        channel_id = (
            int(entry["channel_id"]) if entry.get("channel_id") is not None else None
        )
        created_at = _to_iso(entry.get("created_at"))
        batch_id = entry.get("batch_id")
        return (
            batch_id,
            kind,
            payer_id,
            recipient_id,
            amount_cents,
            currency,
            note,
            created_by,
            guild_id,
            channel_id,
            created_at,
        )

    def record_transaction(
        self,
        *,
        kind: str,
        payer_id: int,
        recipient_id: int,
        amount_cents: int,
        created_by: int,
        currency: str | None = None,
        note: str | None = None,
        batch_id: str | None = None,
        guild_id: int | None = None,
        channel_id: int | None = None,
        created_at: datetime | None = None,
    ) -> IouTransaction:
        txs = self.record_batch(
            [
                {
                    "kind": kind,
                    "payer_id": payer_id,
                    "recipient_id": recipient_id,
                    "amount_cents": amount_cents,
                    "created_by": created_by,
                    "currency": currency,
                    "note": note,
                    "guild_id": guild_id,
                    "channel_id": channel_id,
                    "created_at": created_at,
                }
            ],
            batch_id=batch_id,
        )
        return txs[0]

    def record_batch(
        self,
        entries: Sequence[dict[str, Any]],
        *,
        batch_id: str | None = None,
    ) -> list[IouTransaction]:
        if not entries:
            raise IouError("at least one transaction entry is required")

        validated_rows = []
        for entry in entries:
            merged = dict(entry)
            if batch_id is not None and merged.get("batch_id") is None:
                merged["batch_id"] = batch_id
            validated_rows.append(self._validate_entry(merged))

        self._ensure_db()
        created: list[IouTransaction] = []
        with self._write_lock:
            with closing(self._connect()) as connection, connection:
                for row_params in validated_rows:
                    cursor = connection.execute(
                        """
                        INSERT INTO iou_transactions (
                            batch_id,
                            kind,
                            payer_id,
                            recipient_id,
                            amount_cents,
                            currency,
                            note,
                            created_by,
                            guild_id,
                            channel_id,
                            created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row_params,
                    )
                    row = connection.execute(
                        "SELECT * FROM iou_transactions WHERE id = ?",
                        (cursor.lastrowid,),
                    ).fetchone()
                    if row is None:
                        raise IouError("failed to read inserted transaction")
                    created.append(self._row_to_transaction(row))
        return created

    def get_transaction(self, tx_id: int) -> IouTransaction | None:
        self._ensure_db()
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM iou_transactions WHERE id = ?",
                (int(tx_id),),
            ).fetchone()
        return self._row_to_transaction(row) if row is not None else None

    def void_transaction(
        self,
        tx_id: int,
        *,
        actor_id: int,
        reason: str | None = None,
        voided_at: datetime | None = None,
    ) -> IouTransaction:
        cleaned_reason = normalize_note(reason)
        void_iso = _to_iso(voided_at)
        self._ensure_db()
        with self._write_lock:
            with closing(self._connect()) as connection, connection:
                row = connection.execute(
                    "SELECT * FROM iou_transactions WHERE id = ?",
                    (int(tx_id),),
                ).fetchone()
                if row is None:
                    raise IouError(f"transaction #{int(tx_id)} was not found")
                tx = self._row_to_transaction(row)
                if tx.is_voided:
                    raise IouError(f"transaction #{tx.id} is already voided")
                if int(actor_id) not in {tx.created_by, tx.payer_id, tx.recipient_id}:
                    raise PermissionError(
                        f"you are not part of transaction #{tx.id} and cannot void it"
                    )
                connection.execute(
                    """
                    UPDATE iou_transactions
                    SET voided_at = ?, voided_by = ?, void_reason = ?
                    WHERE id = ? AND voided_at IS NULL
                    """,
                    (void_iso, int(actor_id), cleaned_reason, tx.id),
                )
                updated_row = connection.execute(
                    "SELECT * FROM iou_transactions WHERE id = ?",
                    (tx.id,),
                ).fetchone()
        if updated_row is None:
            raise IouError(f"transaction #{int(tx_id)} could not be voided")
        return self._row_to_transaction(updated_row)

    def get_pairwise_balance_cents(
        self,
        user_id: int,
        other_user_id: int,
        currency: str | None = None,
    ) -> int:
        """Return signed net cents between user_id and other_user_id in currency.

        Positive means other_user_id owes user_id; negative means user_id owes other_user_id.
        """
        cur = normalize_currency(currency, default=IOU_DEFAULT_CURRENCY)
        uid = int(user_id)
        oid = int(other_user_id)
        if uid == oid:
            return 0
        self._ensure_db()
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT COALESCE(
                    SUM(
                        CASE
                            WHEN payer_id = ? AND recipient_id = ? THEN amount_cents
                            WHEN payer_id = ? AND recipient_id = ? THEN -amount_cents
                            ELSE 0
                        END
                    ),
                    0
                ) AS net_cents
                FROM iou_transactions
                WHERE voided_at IS NULL
                  AND currency = ?
                  AND (
                      (payer_id = ? AND recipient_id = ?)
                      OR (payer_id = ? AND recipient_id = ?)
                  )
                """,
                (uid, oid, oid, uid, cur, uid, oid, oid, uid),
            ).fetchone()
        return int(row["net_cents"]) if row is not None else 0

    def get_pairwise_balances(
        self,
        user_id: int,
        other_user_id: int,
        *,
        currency: str | None = None,
    ) -> list[PairBalance]:
        """Return non-zero balances between user_id and other_user_id across currencies."""
        uid = int(user_id)
        oid = int(other_user_id)
        if uid == oid:
            return []
        self._ensure_db()
        params: list[Any] = [uid, oid, oid, uid, uid, oid, oid, uid]
        currency_clause = ""
        if currency is not None:
            currency_clause = "AND currency = ?"
            params.append(normalize_currency(currency))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT
                    currency,
                    SUM(
                        CASE
                            WHEN payer_id = ? AND recipient_id = ? THEN amount_cents
                            WHEN payer_id = ? AND recipient_id = ? THEN -amount_cents
                            ELSE 0
                        END
                    ) AS net_cents
                FROM iou_transactions
                WHERE voided_at IS NULL
                  AND (
                      (payer_id = ? AND recipient_id = ?)
                      OR (payer_id = ? AND recipient_id = ?)
                  )
                  {currency_clause}
                GROUP BY currency
                HAVING net_cents != 0
                ORDER BY ABS(net_cents) DESC, currency ASC
                """,
                params,
            ).fetchall()
        return [
            PairBalance(
                other_user_id=oid,
                currency=str(row["currency"]),
                net_cents=int(row["net_cents"]),
            )
            for row in rows
        ]

    def get_balances(
        self,
        user_id: int,
        *,
        currency: str | None = None,
    ) -> list[PairBalance]:
        """Return all non-zero balances involving user_id."""
        uid = int(user_id)
        self._ensure_db()
        params: list[Any] = [uid, uid, uid, uid]
        currency_clause = ""
        if currency is not None:
            currency_clause = "AND currency = ?"
            params.append(normalize_currency(currency))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT
                    CASE
                        WHEN payer_id = ? THEN recipient_id
                        ELSE payer_id
                    END AS other_user_id,
                    currency,
                    SUM(
                        CASE
                            WHEN payer_id = ? THEN amount_cents
                            ELSE -amount_cents
                        END
                    ) AS net_cents
                FROM iou_transactions
                WHERE voided_at IS NULL
                  AND (payer_id = ? OR recipient_id = ?)
                  {currency_clause}
                GROUP BY other_user_id, currency
                HAVING net_cents != 0
                ORDER BY ABS(net_cents) DESC, other_user_id ASC, currency ASC
                """,
                params,
            ).fetchall()
        return [
            PairBalance(
                other_user_id=int(row["other_user_id"]),
                currency=str(row["currency"]),
                net_cents=int(row["net_cents"]),
            )
            for row in rows
        ]

    def list_transactions(
        self,
        user_id: int,
        *,
        other_user_id: int | None = None,
        currency: str | None = None,
        include_voided: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> list[IouTransaction]:
        uid = int(user_id)
        self._ensure_db()
        conditions = []
        params: list[Any] = []

        if other_user_id is not None:
            oid = int(other_user_id)
            conditions.append(
                "((payer_id = ? AND recipient_id = ?) OR (payer_id = ? AND recipient_id = ?))"
            )
            params.extend([uid, oid, oid, uid])
        else:
            conditions.append("(payer_id = ? OR recipient_id = ?)")
            params.extend([uid, uid])

        if not include_voided:
            conditions.append("voided_at IS NULL")

        if currency is not None:
            conditions.append("currency = ?")
            params.append(normalize_currency(currency))

        safe_limit = max(1, min(int(limit), 100))
        safe_offset = max(0, int(offset))
        params.extend([safe_limit, safe_offset])

        where_sql = " AND ".join(conditions)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM iou_transactions
                WHERE {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()
        return [self._row_to_transaction(row) for row in rows]
