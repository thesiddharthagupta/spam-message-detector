import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from database.history_repository import HistoryRepository
from database.schema import initialize_database


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGES = [
    "pages/1_Dashboard.py",
    "pages/2_Single_Detection.py",
    "pages/3_Bulk_Detection.py",
    "pages/4_Analytics.py",
    "pages/5_History.py",
    "pages/6_About_Model.py",
]


class StreamlitAppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    def test_all_navigation_pages_load(self):
        self.assertFalse(self.app.exception)
        for page in PAGES:
            with self.subTest(page=page):
                self.app.switch_page(page).run()
                self.assertFalse(
                    self.app.exception,
                    f"{page} raised: {[item.message for item in self.app.exception]}",
                )

    def test_single_detection_clear_button_empties_message(self):
        self.app.switch_page("pages/2_Single_Detection.py").run()
        self.app.text_area[0].set_value("message to clear").run()

        self.app.button[0].click().run()

        self.assertEqual(self.app.text_area[0].value, "")
        self.assertFalse(self.app.exception)

    def test_single_and_bulk_detection_save_results_and_offer_download(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "history.db"
            initialize_database(database_path)
            repository = HistoryRepository(database_path)
            self.app.session_state["history_repository"] = repository

            self.app.switch_page("pages/2_Single_Detection.py").run()
            self.app.text_area[0].set_value(
                "Congratulations, claim your prize now"
            ).run()
            buttons = {button.label: button for button in self.app.button}
            buttons["Analyze Message"].click().run()
            self.assertEqual(repository.summary()["total"], 1)

            self.app.switch_page("pages/3_Bulk_Detection.py").run()
            self.app.file_uploader[0].upload(
                "messages.csv",
                b'message,source\n"Claim your prize now",email\n,blank\n'
                b'"See you at lunch",chat\n',
                "text/csv",
            ).run()
            buttons = {button.label: button for button in self.app.button}
            buttons["Run batch analysis"].click().run()

            self.assertFalse(self.app.exception)
            self.assertEqual(repository.summary()["total"], 3)
            self.assertEqual(len(self.app.get("download_button")), 1)
            self.app.session_state["history_repository"] = HistoryRepository(
                APP_PATH.parent / "data" / "spam_detection.db"
            )


if __name__ == "__main__":
    unittest.main()
