"""
Обучение: SentenceTransformer → эмбеддинги, 5 классификаторов, GridSearchCV,
кластеризация, сохранение артефактов для веб-приложения.

Соответствие требованиям:
- **векторизация**: SentenceTransformer (эмбеддинги)
- **5 моделей**: LogisticRegression, RandomForest, XGBoost, MLPClassifier, CatBoost
- **подбор гиперпараметров**: GridSearchCV (>=3 параметров)
- **сравнение метрик до/после**: `artifacts/metrics_comparison.json` (+ страница `/models`)
- **кластеризация**: KMeans + DBSCAN (+ `/clusters`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from review_ml.clustering_utils import run_clustering
from review_ml.config import (
    ARTIFACT_PATH,
    ARTIFACTS_DIR,
    CLUSTER_JSON,
    EMB_PATH,
    EXCEL_PATH,
    MAX_TRAIN_ROWS,
    METRICS_JSON,
    SENTENCE_MODEL_NAME,
)
from review_ml.data_loader import load_reviews_excel, rating_to_sentiment, texts_content_hash
from review_ml.utils import classification_metrics_dict

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None  # type: ignore
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None  # type: ignore


def _ensure_binary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sentiment"] = df["rating"].map(rating_to_sentiment)
    sub = df[df["sentiment"].notna()].reset_index(drop=True)
    return sub


def encode_texts(model_name: str, texts: List[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name)
    emb = st.encode(texts, show_progress_bar=True, batch_size=64)
    return np.asarray(emb, dtype=np.float32)


def grid_models() -> List[Tuple[str, Any, Dict[str, List[Any]]]]:
    """Имя модели, базовый estimator, сетка (минимум 3 гиперпараметра в сетке)."""
    models: List[Tuple[str, Any, Dict[str, List[Any]]]] = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=2000, random_state=42),
            {
                "C": [0.25, 1.0, 4.0],
                "solver": ["lbfgs"],
                "tol": [1e-3, 1e-4],
                "max_iter": [1000, 2000],
            },
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "n_estimators": [80, 140],
                "max_depth": [None, 24],
                "min_samples_leaf": [1, 3],
            },
        ),
    ]
    if XGBClassifier is not None:
        models.append(
            (
                "XGBoost",
                XGBClassifier(
                    random_state=42,
                    n_estimators=120,
                    eval_metric="logloss",
                    tree_method="hist",
                ),
                {
                    "max_depth": [4, 8],
                    "learning_rate": [0.05, 0.1],
                    "subsample": [0.8, 1.0],
                },
            )
        )
    if CatBoostClassifier is not None:
        models.append(
            (
                "CatBoost",
                CatBoostClassifier(
                    verbose=False,
                    random_seed=42,
                    iterations=200,
                    loss_function="Logloss",
                ),
                {
                    "depth": [4, 6, 8],
                    "learning_rate": [0.05, 0.1],
                    "l2_leaf_reg": [1.0, 5.0],
                },
            )
        )
    models.append(
        (
            "MLPClassifier",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            max_iter=400,
                            random_state=42,
                            early_stopping=True,
                            validation_fraction=0.1,
                            n_iter_no_change=8,
                        ),
                    ),
                ]
            ),
            {
                "mlp__hidden_layer_sizes": [(128,), (128, 64)],
                "mlp__alpha": [1e-4, 1e-3],
                "mlp__learning_rate_init": [1e-3, 3e-3],
            },
        )
    )
    return models


def evaluate_clf(clf, X_test, y_test) -> Dict[str, Any]:
    y_pred = clf.predict(X_test)
    m = classification_metrics_dict(y_test, y_pred)
    roc: Dict[str, Any] = {"fpr": [], "tpr": [], "auc": None}
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc["fpr"] = [float(x) for x in fpr[:200]]
        roc["tpr"] = [float(x) for x in tpr[:200]]
        roc["auc"] = float(auc(fpr, tpr))
    return {"metrics": m, "roc": roc}


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_reviews_excel(EXCEL_PATH)
    df_bin = _ensure_binary(df)
    if len(df_bin) < 200:
        raise RuntimeError("Недостаточно бинарных отзывов для обучения")

    if len(df_bin) > MAX_TRAIN_ROWS:
        df_bin = df_bin.sample(MAX_TRAIN_ROWS, random_state=42).reset_index(drop=True)

    texts = df_bin["text"].tolist()
    y = df_bin["sentiment"].astype(int).values

    h = texts_content_hash(texts)
    emb_path = EMB_PATH
    if emb_path.exists():
        old = np.load(emb_path)
        if old.shape[0] != len(texts):
            emb_path.unlink()
    if not emb_path.exists():
        print(f"Считаем эмбеддинги ({SENTENCE_MODEL_NAME})...")
        emb = encode_texts(SENTENCE_MODEL_NAME, texts)
        np.save(emb_path, emb)
    else:
        emb = np.load(emb_path)
        if emb.shape[0] != len(texts):
            print("Пересчёт эмбеддингов (размер не совпал)...")
            emb = encode_texts(SENTENCE_MODEL_NAME, texts)
            np.save(emb_path, emb)

    X_train, X_test, y_train, y_test = train_test_split(
        emb, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rows: List[Dict[str, Any]] = []
    fitted: Dict[str, Any] = {}

    for name, base_est, param_grid in grid_models():
        print(f"\n=== {name} ===")
        default_clf = clone(base_est)
        default_clf.fit(X_train, y_train)
        before = evaluate_clf(default_clf, X_test, y_test)

        gs = GridSearchCV(
            clone(base_est),
            param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        after = evaluate_clf(gs.best_estimator_, X_test, y_test)

        rows.append(
            {
                "model": name,
                "before": before["metrics"],
                "after": after["metrics"],
                "best_params": gs.best_params_,
                "roc_tuned": after["roc"],
            }
        )
        fitted[name] = gs.best_estimator_
        print("До:", before["metrics"], "После:", after["metrics"])

    # лучшая по F1 после тюнинга
    best_name = max(rows, key=lambda r: r["after"]["f1"])["model"]
    print("\nЛучшая модель:", best_name)

    artifact = {
        "sentence_model_name": SENTENCE_MODEL_NAME,
        "best_model_name": best_name,
        "classifiers": fitted,
        "texts_hash": h,
        "n_samples": len(texts),
    }
    # Сохраняем модели сразу — чтобы веб видел ML даже если кластеризация упадёт или её прервут
    joblib.dump(artifact, ARTIFACT_PATH)
    print(f"\nСохранены классификаторы: {ARTIFACT_PATH}")

    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    sent_arr = df_bin["sentiment"].astype(int).values.astype(float)
    try:
        cluster_pack = run_clustering(emb, texts, sent_arr)
        cluster_pack["texts_truncated"] = [str(t)[:400] for t in texts]
        with open(CLUSTER_JSON, "w", encoding="utf-8") as f:
            json.dump(cluster_pack, f, ensure_ascii=False)
        print(f"Кластеризация сохранена: {CLUSTER_JSON}")
    except Exception as exc:
        print("Предупреждение: кластеризация не выполнена:", exc)

    print(f"Готово: {ARTIFACT_PATH}, {METRICS_JSON}")


if __name__ == "__main__":
    main()
