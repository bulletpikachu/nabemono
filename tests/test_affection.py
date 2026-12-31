import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import affection


class AffectionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "affection.csv"
        patcher = patch.object(affection, "AFFECTION_FILE", self.csv_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_update_affection_applies_delta_for_new_and_existing_users(self):
        with patch("builtins.print"):
            affection.update_affection("alice", 10)
            self.assertEqual(55.0, affection.get_affection("alice"))

            affection.update_affection("alice", -4)
            self.assertEqual(53.0, affection.get_affection("alice"))

        self.assertEqual(["alice,53.0"], self.csv_path.read_text(encoding="utf-8").splitlines())

    def test_set_affection_creates_and_updates_users(self):
        affection.set_affection("bob", 82.5)
        self.assertEqual(82.5, affection.get_affection("bob"))

        affection.set_affection("bob", 15)
        self.assertEqual(15.0, affection.get_affection("bob"))

    def test_ranking_and_state_thresholds(self):
        affection.set_affection("alice", 95)
        affection.set_affection("bob", 50)
        affection.set_affection("carol", 5)

        self.assertEqual([("alice", 95.0), ("bob", 50.0), ("carol", 5.0)], affection.affection_ranking())
        self.assertEqual("love", affection.affection_check(95))
        self.assertEqual("neutral", affection.affection_check(50))
        self.assertEqual("hate", affection.affection_check(5))


if __name__ == "__main__":
    unittest.main()
