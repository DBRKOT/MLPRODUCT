"""
Загружает датасет ТОЛЬКО из интернета (без локальной генерации по умолчанию).

Источники (по порядку):
  1) Hugging Face — train split (parquet)
  2) Hugging Face — val split (parquet)
  3) Зеркала CSV (GitHub / UCI)

Результат: data/reviews_dataset.xlsx + импорт в SQLite.

Аналог UCI: Women's E-Commerce Clothing Reviews (CC0).
Экстренный синтетический режим только если установить переменную окружения:
  REVIEW_ML_ALLOW_SYNTHETIC=1
"""

from __future__ import annotations

import os
import urllib.request
from datetime import datetime, timedelta
from io import BytesIO

import numpy as np
import pandas as pd

from review_ml.config import DATA_DIR, EXCEL_PATH
from review_ml.data_loader import rating_to_sentiment
from review_ml.db import import_from_dataframe, init_db

# --- Источники в сети (parquet на Hugging Face Datasets) ---
HF_BASE = (
    "https://huggingface.co/datasets/saattrupdan/womens-clothing-ecommerce-reviews/"
    "resolve/main/data/"
)
HF_PARQUET_URLS = (
    HF_BASE + "train-00000-of-00001-44ddebcb331919e6.parquet",
    HF_BASE + "val-00000-of-00001-05d5472790853fad.parquet",
    HF_BASE + "test-00000-of-00001-90b9c3d0edf6fc3c.parquet",
)

CSV_MIRRORS = (
    "https://raw.githubusercontent.com/amankharwal/Website-data/master/"
    "Womens%20Clothing%20E-Commerce%20Reviews.csv",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00562/"
    "Womens%20E-Commerce%20Clothing%20Reviews.csv",
)


def _read_parquet_url(url: str) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "ReviewML/1.0 (educational)"})
    with urllib.request.urlopen(req, timeout=180) as r:
        raw = r.read()
    return pd.read_parquet(BytesIO(raw))


def _read_csv_url(url: str) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "ReviewML/1.0 (educational)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    df = pd.read_csv(BytesIO(raw))
    if "Review Text" not in df.columns and len(df.columns) > 1:
        try:
            df = pd.read_csv(BytesIO(raw), index_col=0)
        except Exception:
            pass
    return df


def download_raw_from_internet() -> tuple[pd.DataFrame, str]:
    """
    Скачивает датасет из сети. Возвращает (DataFrame, canonical_url_или_описание).
    """
    last_err: Exception | None = None

    for url in HF_PARQUET_URLS:
        try:
            df = _read_parquet_url(url)
            if len(df) > 50:
                return df, url
        except Exception as e:
            last_err = e
            continue

    for url in CSV_MIRRORS:
        try:
            df = _read_csv_url(url)
            if len(df) > 50:
                return df, url
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(
        "Не удалось скачать датасет из интернета (HF parquet и CSV-зеркала недоступны). "
        f"Последняя ошибка: {last_err!r}. Проверьте VPN/интернет и повторите запуск."
    )


def synthetic_raw(n: int = 2500) -> pd.DataFrame:
    """Только для отладки без сети — по умолчанию не используется."""
    rng = np.random.default_rng(7)
    pos = [
        "Great quality and fits perfectly, very happy with purchase.",
        "Love this item, soft fabric and true to size.",
        "Excellent dress for the price, would buy again.",
        "Amazing style and comfortable all day.",
        "Five stars, fast shipping and beautiful color.",
    ]
    neg = [
        "Poor quality fabric, disappointed with this purchase.",
        "Does not match the description, looks cheap.",
        "Terrible fit and material feels rough.",
        "Arrived damaged, not worth the money.",
        "Very unhappy, would not recommend this product.",
    ]
    neu = [
        "It is okay for casual wear, nothing special.",
        "Average product, meets basic expectations only.",
    ]
    products = ["Dresses", "Knits", "Blouses", "Pants", "Jackets", "Skirts"]
    texts, ratings, classes = [], [], []
    for _ in range(n):
        pr = rng.choice(products)
        r = int(rng.integers(1, 6))
        if r >= 4:
            texts.append(rng.choice(pos))
        elif r <= 2:
            texts.append(rng.choice(neg))
        else:
            texts.append(rng.choice(neu))
        ratings.append(r)
        classes.append(pr)
    return pd.DataFrame(
        {"Review Text": texts, "Rating": ratings, "Class Name": classes}
    )


def _normalize_uci_like(raw: pd.DataFrame) -> pd.DataFrame:
    """Приводит к колонкам Review Text, Rating, Class Name."""
    rename = {}
    if "review_text" in raw.columns:
        rename["review_text"] = "Review Text"
    if "class_name" in raw.columns:
        rename["class_name"] = "Class Name"
    if (
        "department_name" in raw.columns
        and "Class Name" not in raw.columns
        and "class_name" not in raw.columns
    ):
        rename["department_name"] = "Class Name"
    if rename:
        raw = raw.rename(columns=rename)
    if "Rating" not in raw.columns and "rating" in raw.columns:
        raw = raw.rename(columns={"rating": "Rating"})
    if "Review Text" not in raw.columns:
        raise ValueError("No text column after normalize")
    if "Class Name" not in raw.columns:
        raw["Class Name"] = "General"
    return raw


def build_project_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    raw = _normalize_uci_like(raw)
    col_text = "Review Text"
    rating_col = "Rating"
    product_col = "Class Name"

    df = pd.DataFrame(
        {
            "text": raw[col_text].fillna("").astype(str),
            "rating": pd.to_numeric(raw[rating_col], errors="coerce"),
            "product": raw[product_col].fillna("Other").astype(str),
        }
    )
    df = df.dropna(subset=["rating", "text"])
    df = df[df["text"].str.len() > 5]

    n = len(df)
    rng = np.random.default_rng(42)
    base = datetime(2024, 1, 1)
    df["date"] = [base + timedelta(days=int(d)) for d in rng.integers(0, 400, size=n)]
    df["user_id"] = rng.integers(1, 5000, size=n)
    df["user_name"] = ["user_" + str(int(i)) for i in df["user_id"]]
    df["phone"] = [
        "+79" + "".join(str(x) for x in rng.integers(0, 10, size=9)) for _ in range(n)
    ]
    df["rating"] = df["rating"].clip(1, 5).astype(int)
    df["sentiment"] = df["rating"].map(rating_to_sentiment)
    return df.reset_index(drop=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    allow_fake = os.environ.get("REVIEW_ML_ALLOW_SYNTHETIC", "").strip() in ("1", "true", "yes")

    print("Загрузка датасета только из интернета (HF, затем CSV-зеркала)...")
    try:
        raw, src_url = download_raw_from_internet()
        source = f"internet: {src_url}"
    except RuntimeError as e:
        if allow_fake:
            print("WARNING: REVIEW_ML_ALLOW_SYNTHETIC=1 — используется синтетика (не для сдачи).")
            raw = synthetic_raw(2500)
            source = "synthetic (debug only)"
        else:
            raise SystemExit(str(e)) from e

    df = build_project_dataset(raw)
    df.to_excel(EXCEL_PATH, index=False, engine="openpyxl")

    meta_path = DATA_DIR / "dataset_source.txt"
    meta_path.write_text(
        "Источник данных: интернет\n"
        f"URL: {source}\n"
        "Описание: saattrupdan/womens-clothing-ecommerce-reviews (Hugging Face) / зеркала UCI.\n",
        encoding="utf-8",
    )

    print(f"Источник: {source}")
    print(f"Сохранено: {EXCEL_PATH} ({len(df)} строк)")
    print(f"Метаданные: {meta_path}")
    init_db()
    n = import_from_dataframe(df, replace=True)
    print(f"Импортировано в SQLite: {n} записей")


if __name__ == "__main__":
    main()
