import json
import unittest

from src.memory_extractor import _parse_extraction


class MemoryExtractorTests(unittest.TestCase):
    def test_parse_valid_memory(self):
        result = _parse_extraction(
            json.dumps(
                {
                    "should_store": True,
                    "memory": "bushima prefers short answers",
                    "importance": 2,
                }
            )
        )

        self.assertEqual(
            {"memory": "bushima prefers short answers", "importance": 2},
            result,
        )

    def test_parse_ignores_malformed_json(self):
        self.assertIsNone(_parse_extraction("not json"))

    def test_parse_ignores_should_store_false(self):
        self.assertIsNone(
            _parse_extraction(
                json.dumps(
                    {
                        "should_store": False,
                        "memory": "bushima prefers short answers",
                        "importance": 2,
                    }
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
