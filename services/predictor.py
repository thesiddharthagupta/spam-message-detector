from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import streamlit as st

from detector import build_spam_model


@dataclass(frozen=True)
class Prediction:
    label: str
    probability: float | None
    probability_available: bool


class SpamPredictor:
    def __init__(self) -> None:
        self.model = None
        self.model_version = "illustrative-bundled-v1"
        self.status = "Not loaded"
        self.error: str | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        try:
            self.model = build_spam_model()
            self.status = "Ready"
        except Exception as exc:
            self.status = "Error"
            self.error = str(exc)
            raise RuntimeError("The bundled model could not be loaded.") from exc

    def predict_one(self, text: str) -> Prediction:
        self.load()
        return self.predict_many([text])[0]

    def predict_many(self, texts: Iterable[str]) -> list[Prediction]:
        self.load()
        text_list = list(texts)
        if not text_list:
            return []

        raw_predictions = self.model.predict(text_list)
        probabilities = None
        if hasattr(self.model, "predict_proba"):
            try:
                probability_matrix = self.model.predict_proba(text_list)
                classes = list(getattr(self.model, "classes_", []))
                spam_index = classes.index(1) if 1 in classes else None
                if spam_index is not None:
                    probabilities = [float(row[spam_index]) for row in probability_matrix]
            except (AttributeError, ValueError, IndexError):
                probabilities = None

        results = []
        for index, raw_label in enumerate(raw_predictions):
            if raw_label == 1:
                label = "Spam"
            elif raw_label == 0:
                label = "Not Spam"
            else:
                label = "Spam" if str(raw_label).lower() in {"spam", "true", "1"} else "Not Spam"
            probability = probabilities[index] if probabilities is not None else None
            results.append(
                Prediction(
                    label=label,
                    probability=probability,
                    probability_available=probability is not None,
                )
            )
        return results


@st.cache_resource
def get_predictor() -> SpamPredictor:
    return SpamPredictor()
