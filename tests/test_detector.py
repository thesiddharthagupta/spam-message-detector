import unittest

from detector import analyze_message, build_spam_model, check_link, extract_urls


class LinkDetectionTests(unittest.TestCase):
    def test_extracts_links_and_ignores_email_domains(self):
        links = extract_urls("Write to help@example.com or visit https://example.org/page.")

        self.assertEqual(links, ("https://example.org/page",))

    def test_flags_reserved_hosts_and_private_addresses(self):
        self.assertEqual(check_link("https://login.example").status, "invalid")
        self.assertEqual(check_link("http://192.168.1.10/account").status, "invalid")

    def test_flags_shortened_and_unencrypted_links_as_suspicious(self):
        self.assertEqual(check_link("https://bit.ly/claim").status, "suspicious")
        self.assertEqual(check_link("http://example.org/login").status, "suspicious")

    def test_accepts_a_normal_public_https_url_as_format_valid(self):
        result = check_link("https://example.org/news")

        self.assertEqual(result.status, "format_valid")
        self.assertEqual(result.domain, "example.org")


class MessageDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_spam_model()

    def test_spam_text_scores_higher_than_ordinary_text(self):
        spam = analyze_message(
            "Urgent! Claim your free prize now and verify your account immediately",
            self.model,
        )
        ordinary = analyze_message(
            "Hi, are we still meeting for lunch tomorrow?",
            self.model,
        )

        self.assertGreater(spam.spam_probability, ordinary.spam_probability)

    def test_invalid_link_is_reported_even_in_an_ordinary_message(self):
        result = analyze_message(
            "Here is the agenda for our meeting: https://intranet.invalid/agenda",
            self.model,
        )

        self.assertEqual(len(result.invalid_links), 1)


if __name__ == "__main__":
    unittest.main()
