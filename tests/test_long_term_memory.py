import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.long_term_memory import LongTermMemory


class FakeEmbedder:
    def embed(self, texts):
        for text in texts:
            lower = text.lower()
            if "short" in lower or "terse" in lower:
                yield np.array([1.0, 0.0, 0.0], dtype=np.float32)
            elif "music" in lower:
                yield np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                yield np.array([0.0, 0.0, 1.0], dtype=np.float32)


class LongTermMemoryTests(unittest.TestCase):
    def make_memory(self, db_path):
        return LongTermMemory(
            db_path=db_path,
            embedding_model="fake-model",
            top_k=5,
            min_score=0.35,
            embedder=FakeEmbedder(),
        )

    def test_embedding_serialization_round_trip(self):
        vector = np.array([0.25, 0.5, 0.75], dtype=np.float32)
        blob = LongTermMemory._serialize_embedding(vector)
        restored = LongTermMemory._deserialize_embedding(blob)
        np.testing.assert_array_equal(vector, restored)

    def test_remember_and_search_ranks_relevant_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = self.make_memory(Path(temp_dir) / "memory.sqlite3")
            short_id = memory.remember(
                user_id=1,
                username="bushima",
                channel_id=10,
                content="bushima prefers short answers",
                source_message_id=100,
                importance=2,
            )
            memory.remember(
                user_id=1,
                username="bushima",
                channel_id=10,
                content="bushima likes music recommendations",
                source_message_id=101,
                importance=1,
            )

            results = memory.search("please be terse", user_id=1, channel_id=10)

        self.assertEqual(short_id, results[0].id)
        self.assertEqual("bushima prefers short answers", results[0].content)
        self.assertGreaterEqual(results[0].score, 0.99)

    def test_forget_deletes_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = self.make_memory(Path(temp_dir) / "memory.sqlite3")
            memory_id = memory.remember(
                user_id=1,
                username="bushima",
                channel_id=10,
                content="bushima prefers short answers",
            )

            self.assertTrue(memory.forget(memory_id))
            self.assertEqual([], memory.search("short answers", min_score=0))

    def test_clear_user_deletes_only_matching_username(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = self.make_memory(Path(temp_dir) / "memory.sqlite3")
            memory.remember(1, "bushima", 10, "bushima prefers short answers")
            memory.remember(2, "friend", 10, "friend prefers short answers")

            deleted = memory.clear_user("bushima")
            friend_results = memory.search("short answers", user_id=2, min_score=0)

        self.assertEqual(1, deleted)
        self.assertEqual(1, len(friend_results))
        self.assertEqual("friend", friend_results[0].username)


if __name__ == "__main__":
    unittest.main()
