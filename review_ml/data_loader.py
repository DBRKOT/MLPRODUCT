"""Загрузка датасета из Excel и подготовка признаков."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED_COLS = ("text", "rating", "product", "date", "user_id", "user_name", "phone")


def rating_to_sentiment(rating: float) -> Optional[int]:
    """1 — позитив, 0 — негатив, None — нейтраль (3 звезды)."""
    if pd.isna(rating):
        return None
    r = int(round(float(rating)))
    if r >= 4:
        return 1
    if r <= 2:
        return 0
    return None


def load_reviews_excel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Нет файла датасета: {path}")
    df = pd.read_excel(path, engine="openpyxl")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"В Excel не хватает колонок: {missing}")
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["product"] = df["product"].fillna("Unknown").astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").fillna(0).astype(int)
    df["user_name"] = df["user_name"].fillna("").astype(str)
    df["phone"] = df["phone"].fillna("").astype(str)
    df["sentiment"] = df["rating"].map(rating_to_sentiment)
    return df


def texts_content_hash(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:16]
