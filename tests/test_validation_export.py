import io
import unittest

import pandas as pd

from utils.export import dataframe_to_csv
from utils.validation import MAX_CSV_BYTES, MAX_MESSAGE_LENGTH, preview_csv, validate_message


class UploadedFile:
    def __init__(self, content: bytes):
        self.content = content
        self.size = len(content)

    def getvalue(self) -> bytes:
        return self.content


class ValidationAndExportTests(unittest.TestCase):
    def test_message_validation_rejects_empty_and_overlong_text(self):
        self.assertIsNotNone(validate_message(" \n "))
        self.assertIsNotNone(validate_message("x" * (MAX_MESSAGE_LENGTH + 1)))
        self.assertIsNone(validate_message("A valid message"))

    def test_csv_preview_rejects_oversized_upload(self):
        upload = UploadedFile(b"")
        upload.size = MAX_CSV_BYTES + 1

        data, error = preview_csv(upload)

        self.assertTrue(data.empty)
        self.assertIn("5 MB", error)

    def test_csv_preview_reports_parse_errors(self):
        data, error = preview_csv(UploadedFile(b'"unfinished'))

        self.assertTrue(data.empty)
        self.assertIn("parse the CSV", error)

    def test_csv_export_escapes_spreadsheet_formulas(self):
        data = pd.DataFrame({"message": ["=1+1", "ordinary text"]})

        exported = dataframe_to_csv(data)
        restored = pd.read_csv(io.BytesIO(exported), dtype=str)

        self.assertEqual(restored["message"].tolist(), ["'=1+1", "ordinary text"])


if __name__ == "__main__":
    unittest.main()
