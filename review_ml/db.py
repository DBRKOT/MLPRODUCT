0"""SQLite: отзывы и синхронизация с Excel.

Соответствие требованиям:
- **SQLite**: хранение отзывов, добавление из веба, импорт из Excel
- **топ товаров по доле позитива**: `top_products_by_positive_share`
- **топ-слова негатива**: `top_negative_words`
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pandas as pd

from review_ml.config import DB_PATH


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating INTEGER NOT NULL,
            product TEXT NOT NULL,
            date TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            user_name TEXT,
            phone TEXT,
            sentiment INTEGER,
            source TEXT DEFAULT 'import'
        );
        """
    )
    conn.commit()
    conn.close()


def import_from_dataframe(df: pd.DataFrame, replace: bool = False) -> int:
    init_db()
    conn = get_connection()
    if replace:
        conn.execute("DELETE FROM reviews")
    rows = 0
    for _, row in df.iterrows():
        sent = row.get("sentiment")
        sent_val = None if pd.isna(sent) else int(sent)
        d = row["date"]
        if pd.isna(d):
            ds = datetime.utcnow().isoformat()
        else:
            ds = pd.Timestamp(d).isoformat()
        conn.execute(
            """
            INSERT INTO reviews (text, rating, product, date, user_id, user_name, phone, sentiment, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'import')
            """,
            (
                str(row["text"])[:8000],
                int(row["rating"]),
                str(row["product"])[:500],
                ds,
                int(row["user_id"]),
                str(row.get("user_name", ""))[:200],
                str(row.get("phone", ""))[:50],
                sent_val,
            ),
        )
        rows += 1
    conn.commit()
    conn.close()
    return rows


def insert_user_review(
    text: str,
    rating: int,
    product: str,
    user_id: int,
    user_name: str,
    phone: str,
    sentiment: Optional[int],
) -> int:
    init_db()
    conn = get_connection()
    cur = conn.execute(
        """
        INSERT INTO reviews (text, rating, product, date, user_id, user_name, phone, sentiment, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'web')
        """,
        (
            text[:8000],
            int(rating),
            product[:500],
            datetime.utcnow().isoformat(),
            user_id,
            user_name[:200],
            phone[:50],
            sentiment,
        ),
    )
    conn.commit()
    rid = int(cur.lastrowid)
    conn.close()
    return rid


def fetch_all_reviews() -> pd.DataFrame:
    init_db()
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM reviews ORDER BY id", conn)
    conn.close()
    if len(df) and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def top_products_by_positive_share(df: pd.DataFrame, min_reviews: int = 5) -> pd.DataFrame:
    """Топ товаров по доле позитивных отзывов (sentiment==1 среди известной тональности)."""
    sub = df[df["sentiment"].notna()].copy()
    if sub.empty:
        return pd.DataFrame(columns=["product", "positive_share", "n"])
    g = sub.groupby("product").agg(n=("sentiment", "size"), pos=("sentiment", "sum"))
    g = g[g["n"] >= min_reviews]
    g["positive_share"] = g["pos"] / g["n"]
    g = g.sort_values("positive_share", ascending=False)
    return g.reset_index()[["product", "positive_share", "n"]]


def top_negative_words(df: pd.DataFrame, k: int = 5) -> List[Tuple[str, int]]:
    from collections import Counter
    import re

    neg = df[df["sentiment"] == 0]["text"].fillna("").str.lower()
    words: Counter[str] = Counter()
    for t in neg:
        for w in re.findall(r"[a-zа-яё]{3,}", str(t)):
            words[w] += 1
    return words.most_common(k)
