"""Маскировка ПДн и предсказание тональности.

Соответствие требованиям:
- **защита персональных данных**: `mask_phone`, `mask_name`
- **классификация тональности**: `predict_sentiment` возвращает “позитивный/негативный” и % уверенности
"""

from __future__ import annotations

from typing import Any, Literal, Tuple


def mask_phone(phone: str) -> str:
    if not phone or not isinstance(phone, str):
        return phone or ""
    if len(phone) >= 10:
        return phone[:4] + "***" + phone[-4:]
    return phone


def mask_name(name: str) -> str:
    if not name or not isinstance(name, str):
        return name or ""
    if len(name) <= 3:
        return name[0] + "*" * (len(name) - 1) if name else ""
    return name[:2] + "*" * (len(name) - 4) + name[-2:]


def predict_sentiment(
    text: str,
    classifier: Any,
    embedder: Any,
) -> Tuple[Literal["позитивный", "негативный"], float]:
    """
    Возвращает метку на русском и долю уверенности (max вероятность класса).
    classifier — sklearn-модель с predict_proba; embedder — SentenceTransformer.
    """
    t = (str(text) if text is not None else "").strip() or " "
    vec = embedder.encode([t], show_progress_bar=False)
    probs = classifier.predict_proba(vec)[0]
    pred_int = int(classifier.predict(vec)[0])
    confidence = float(max(probs))
    label: Literal["позитивный", "негативный"] = (
        "позитивный" if pred_int == 1 else "негативный"
    )
    return label, confidence


def classification_metrics_dict(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
