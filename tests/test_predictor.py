import unittest

import numpy as np

from services.predictor import SpamPredictor


class EstimatorWithoutProbability:
    def predict(self, texts):
        return np.array([0] * len(texts))


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = SpamPredictor()
        cls.predictor.load()

    def test_predicts_both_normalized_classes(self):
        spam = self.predictor.predict_one(
            "Urgent! Claim your free prize and verify your account now"
        )
        ordinary = self.predictor.predict_one(
            "Hi, are we still meeting for lunch tomorrow?"
        )

        self.assertEqual(spam.label, "Spam")
        self.assertEqual(ordinary.label, "Not Spam")
        self.assertTrue(spam.probability_available)
        self.assertIsInstance(spam.probability, float)

    def test_predict_many_matches_single_length(self):
        texts = ["Free prize claim now", "Let's meet for lunch"]
        results = self.predictor.predict_many(texts)

        self.assertEqual(len(results), len(texts))

    def test_probability_is_omitted_when_estimator_does_not_support_it(self):
        predictor = SpamPredictor()
        predictor.model = EstimatorWithoutProbability()

        result = predictor.predict_one("A message")

        self.assertEqual(result.label, "Not Spam")
        self.assertIsNone(result.probability)
        self.assertFalse(result.probability_available)


if __name__ == "__main__":
    unittest.main()
