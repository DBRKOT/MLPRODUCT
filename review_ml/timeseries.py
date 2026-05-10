"""Прогнозирование количества отзывов (временные ряды).

Соответствие требованиям:
- **прогнозирование количества отзывов**: прогноз на 3 дня вперёд по дневным агрегатам.

Модель: простая LinearRegression по признакам (день недели + лаги 1..3), как в лекции.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def forecast_next_days(df: pd.DataFrame, horizon: int = 3) -> List[Tuple[date, int]]:
    """Возвращает прогноз (date, predicted_count) на `horizon` дней вперёд.

    Требует колонку `date` (datetime) в df.
    """
    if df is None or len(df) == 0 or "date" not in df.columns:
        return []

    d = df.copy()
    d["day"] = pd.to_datetime(d["date"], errors="coerce").dt.date
    daily = d.groupby("day").size().reset_index(name="reviews_count")
    daily = daily.sort_values("day")
    if len(daily) < 10:
        return []

    daily["day_of_week"] = pd.to_datetime(daily["day"]).dt.dayofweek
    for lag in (1, 2, 3):
        daily[f"lag_{lag}"] = daily["reviews_count"].shift(lag)
    daily = daily.dropna().reset_index(drop=True)
    if len(daily) < 10:
        return []

    feature_cols = ["day_of_week", "lag_1", "lag_2", "lag_3"]
    X = daily[feature_cols].values
    y = daily["reviews_count"].values

    model = LinearRegression()
    model.fit(X, y)

    # рекурсивный прогноз на будущее
    last_day = daily["day"].iloc[-1]
    last_counts = daily["reviews_count"].iloc[-3:].tolist()
    out: List[Tuple[date, int]] = []
    curr_day = last_day

    for _ in range(horizon):
        curr_day = curr_day + timedelta(days=1)
        dow = pd.to_datetime(curr_day).dayofweek
        x_new = np.array([[dow, last_counts[-1], last_counts[-2], last_counts[-3]]], dtype=float)
        pred = float(model.predict(x_new)[0])
        pred_i = int(max(0, round(pred)))
        out.append((curr_day, pred_i))
        last_counts = last_counts[1:] + [pred_i]

    return out

