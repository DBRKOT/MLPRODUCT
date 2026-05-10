"""User-based collaborative filtering по матрице user × product (рейтинги).

Соответствие требованиям:
- **персонализированные рекомендации**: user-based CF (поиск похожих пользователей)
- **user_id в cookies/сессии**: генерируется и хранится в `review_ml/app.py`
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_user_item_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, list, list]:
    """Строки — user_id, столбцы — product, значения — средний рейтинг пользователя по товару."""
    m = df.pivot_table(index="user_id", columns="product", values="rating", aggfunc="mean")
    m = m.fillna(0.0)
    users = list(m.index.astype(int))
    products = list(m.columns.astype(str))
    return m, users, products


def recommend_for_user(
    df: pd.DataFrame,
    user_id: int,
    top_n: int = 5,
    n_similar_users: int = 12,
) -> List[Tuple[str, float]]:
    """
    Находит похожих пользователей по косинусу строк матрицы и предсказывает скор для товаров,
    которые пользователь ещё не оценивал (средневзвешенная оценка соседей).
    """
    if df.empty or "user_id" not in df.columns:
        return []
    m, users, products = build_user_item_matrix(df)
    uid = int(user_id)
    if uid not in users:
        # холодный старт: популярные товары по среднему рейтингу
        pop = df.groupby("product")["rating"].mean().sort_values(ascending=False)
        return [(str(p), float(pop[p])) for p in pop.head(top_n).index]

    ui = users.index(uid)
    mat = m.values
    sims = cosine_similarity(mat[ui : ui + 1], mat)[0]
    idx = np.argsort(-sims)[1 : n_similar_users + 1]

    user_vec = mat[ui]
    unrated = np.where(user_vec == 0)[0]
    if len(unrated) == 0:
        unrated = np.arange(mat.shape[1])

    scores: List[Tuple[str, float]] = []
    for j in unrated:
        num = 0.0
        den = 0.0
        for nb in idx:
            w = sims[nb]
            if w <= 0:
                continue
            r = mat[nb, j]
            if r <= 0:
                continue
            num += w * r
            den += abs(w)
        pred = num / den if den > 0 else 0.0
        scores.append((products[j], float(pred)))

    scores.sort(key=lambda x: x[1], reverse=True)
    seen = set()
    out: List[Tuple[str, float]] = []
    for p, s in scores:
        if p in seen:
            continue
        seen.add(p)
        out.append((p, s))
        if len(out) >= top_n:
            break
    return out
