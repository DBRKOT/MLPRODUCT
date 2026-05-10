"""Минимальные unit-тесты (pytest)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from review_ml.data_loader import load_reviews_excel, rating_to_sentiment
from review_ml.recommender import recommend_for_user
from review_ml.utils import (
    classification_metrics_dict,
    mask_name,
    mask_phone,
    predict_sentiment,
)


def test_mask_phone():
    assert "+7999***1234" in mask_phone("+799912341234") or len(mask_phone("+799912341234")) < len(
        "+799912341234"
    )


def test_mask_name():
    m = mask_name("Клиент_12")
    assert "*" in m


def test_predict_sentiment_mock():
    class Clf:
        def predict(self, X):
            return np.array([1])

        def predict_proba(self, X):
            return np.array([[0.2, 0.8]])

    class Emb:
        def encode(self, texts, show_progress_bar=False):
            return np.zeros((len(texts), 8), dtype=np.float32)

    label, conf = predict_sentiment("nice product", Clf(), Emb())
    assert label == "позитивный"
    assert conf >= 0.79


def test_load_excel_requires_file(tmp_path):
    p = tmp_path / "missing.xlsx"
    with pytest.raises(FileNotFoundError):
        load_reviews_excel(p)


def test_classification_metrics():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    m = classification_metrics_dict(y_true, y_pred)
    assert "f1" in m and 0 <= m["f1"] <= 1


def test_recommendations_cold_start():
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "product": ["A", "B", "A"],
            "rating": [5, 4, 3],
        }
    )
    recs = recommend_for_user(df, user_id=9999, top_n=2)
    assert isinstance(recs, list)


def test_rating_to_sentiment_edges():
    assert rating_to_sentiment(5) == 1
    assert rating_to_sentiment(1) == 0
    assert rating_to_sentiment(3) is None
