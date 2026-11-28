import tempfile
import unittest
from pathlib import Path

from database.history_repository import HistoryRepository
from database.schema import initialize_database


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.directory.name) / "history.db"
        initialize_database(self.database_path)
        self.repository = HistoryRepository(self.database_path)

    def tearDown(self):
        self.directory.cleanup()

    def test_history_persists_and_clears(self):
        self.repository.add(
            "2026-11-28T12:00:00+00:00",
            "Test message",
            "Spam",
            0.91,
            "single",
            "test-v1",
        )

        records = self.repository.list_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["predicted_label"], "Spam")

        self.repository.clear()
        self.assertEqual(self.repository.summary()["total"], 0)


if __name__ == "__main__":
    unittest.main()
