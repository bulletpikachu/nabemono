import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class MemoryRecord:
    id: int
    user_id: int
    username: str
    channel_id: int
    content: str
    source_message_id: int | None
    importance: int
    score: float | None = None


class LongTermMemory:
    def __init__(self, db_path, embedding_model, top_k=5, min_score=0.35, embedder=None):
        self.db_path = Path(db_path)
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.min_score = min_score
        self._embedder = embedder
        self._init_db()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    source_message_id INTEGER,
                    importance INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_user_channel
                ON memories(user_id, channel_id)
                """
            )

    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(model_name=self.embedding_model)
        return self._embedder

    def _embed(self, text):
        vector = next(self.embedder.embed([text]))
        return np.asarray(vector, dtype=np.float32)

    @staticmethod
    def _serialize_embedding(vector):
        return np.asarray(vector, dtype=np.float32).tobytes()

    @staticmethod
    def _deserialize_embedding(blob):
        return np.frombuffer(blob, dtype=np.float32)

    @staticmethod
    def _cosine_similarity(left, right):
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if denominator == 0:
            return 0.0
        return float(np.dot(left, right) / denominator)

    def remember(self, user_id, username, channel_id, content, source_message_id=None, importance=1):
        content = content.strip()
        if not content:
            return None

        now = datetime.now(timezone.utc).isoformat()
        embedding = self._serialize_embedding(self._embed(content))

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO memories (
                    user_id, username, channel_id, content, source_message_id,
                    importance, created_at, updated_at, embedding
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    username,
                    channel_id,
                    content,
                    source_message_id,
                    int(importance),
                    now,
                    now,
                    embedding,
                ),
            )
            return cursor.lastrowid

    def search(self, query, top_k=None, min_score=None, user_id=None, channel_id=None):
        if not isinstance(query, str):
            return []
        query = query.strip()
        if not query:
            return []

        top_k = top_k if top_k is not None else self.top_k
        min_score = min_score if min_score is not None else self.min_score
        query_embedding = self._embed(query)

        clauses = []
        params = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if channel_id is not None:
            clauses.append("channel_id = ?")
            params.append(channel_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, user_id, username, channel_id, content, source_message_id,
                   importance, embedding
            FROM memories
            {where}
        """

        results = []
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        for row in rows:
            memory_embedding = self._deserialize_embedding(row[7])
            score = self._cosine_similarity(query_embedding, memory_embedding)
            if score >= min_score:
                results.append(
                    MemoryRecord(
                        id=row[0],
                        user_id=row[1],
                        username=row[2],
                        channel_id=row[3],
                        content=row[4],
                        source_message_id=row[5],
                        importance=row[6],
                        score=score,
                    )
                )

        results.sort(key=lambda memory: (memory.score, memory.importance), reverse=True)
        return results[:top_k]

    def forget(self, memory_id):
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    def clear_user(self, username):
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memories WHERE lower(username) = lower(?)",
                (username,),
            )
            return cursor.rowcount

    def list_for_user(self, username, limit=10):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, username, channel_id, content, source_message_id,
                       importance
                FROM memories
                WHERE lower(username) = lower(?)
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (username, limit),
            ).fetchall()

        return [
            MemoryRecord(
                id=row[0],
                user_id=row[1],
                username=row[2],
                channel_id=row[3],
                content=row[4],
                source_message_id=row[5],
                importance=row[6],
            )
            for row in rows
        ]
