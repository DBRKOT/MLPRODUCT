"""Сохраняет сводные графики в student_report.png.

Соответствие требованиям:
- «3»: тональность (функция предсказания), топ по доле позитива, топ-слова негатива, маскировка ПДн, графики.
- доп.: прогноз количества отзывов (временные ряды) — на 3 дня вперёд.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from review_ml.config import BASE_DIR, EXCEL_PATH
from review_ml.data_loader import load_reviews_excel
from review_ml.db import top_products_by_positive_share, fetch_all_reviews
from review_ml.timeseries import forecast_next_days
from review_ml.utils import mask_name, mask_phone


def main() -> None:
    out = BASE_DIR / "student_report.png"
    if EXCEL_PATH.exists():
        df = load_reviews_excel(EXCEL_PATH)
    else:
        df = fetch_all_reviews()
    df_bin = df[df["sentiment"].notna()].copy()

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle("Отчёт: анализ отзывов", fontsize=14)

    axes[0, 0].hist(df["rating"], bins=5, edgecolor="black", color="steelblue", alpha=0.75)
    axes[0, 0].set_title("Распределение оценок")

    pos_top = top_products_by_positive_share(df, min_reviews=5).head(8)
    if len(pos_top):
        axes[0, 1].barh(pos_top["product"], pos_top["positive_share"], color="seagreen", alpha=0.8)
        axes[0, 1].invert_yaxis()
        axes[0, 1].set_title("Топ товаров по доле позитива")
        axes[0, 1].set_xlabel("Доля позитива")

    forecast = forecast_next_days(df, horizon=3)
    if forecast:
        xs = [str(d) for d, _ in forecast]
        ys = [p for _, p in forecast]
        axes[0, 2].bar(xs, ys, color="orange", alpha=0.8)
        axes[0, 2].set_title("Прогноз отзывов (3 дня)")
        axes[0, 2].tick_params(axis="x", rotation=25)
    else:
        axes[0, 2].axis("off")
        axes[0, 2].text(0, 0.6, "Недостаточно данных\nдля прогноза", fontsize=11)

    from collections import Counter
    import re

    neg = df_bin[df_bin["sentiment"] == 0]["text"].fillna("").str.lower()
    words: Counter[str] = Counter()
    for t in neg:
        for w in re.findall(r"[a-zа-яё]{3,}", str(t)):
            words[w] += 1
    top5 = words.most_common(5)
    if top5:
        axes[1, 0].bar([w for w, _ in top5], [c for _, c in top5], color="coral")
        axes[1, 0].set_title("5 частых слов в негативных")
        axes[1, 0].tick_params(axis="x", rotation=35)

    ph = str(df.get("phone", pd.Series([""])).iloc[0] or "+79991234567")
    nm = str(df.get("user_name", pd.Series(["Клиент"])).iloc[0] or "Клиент")
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0,
        0.6,
        f"Маскировка ПДн:\nТелефон: {ph} → {mask_phone(ph)}\nИмя: {nm} → {mask_name(nm)}",
        fontsize=11,
        va="top",
    )

    axes[1, 2].axis("off")
    axes[1, 2].text(
        0,
        0.7,
        "По заданию:\n- топ по доле позитива\n- топ-слова негатива\n- прогноз отзывов\n- маскировка ПДн",
        fontsize=11,
        va="top",
    )

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("Сохранено:", out)


if __name__ == "__main__":
    main()
