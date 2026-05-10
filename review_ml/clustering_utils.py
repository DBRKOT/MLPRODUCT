"""Кластеризация отзывов: KMeans/DBSCAN и признаки для визуализации.

Соответствие требованиям:
- **кластеризация**: KMeans и DBSCAN
- **визуализация**: PCA 2D (и t-SNE на подвыборке)
- **интерпретация**: топ-10 слов + доля позитивных отзывов в кластере
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def top_words_for_texts(texts: List[str], k: int = 10) -> List[str]:
    c: Counter[str] = Counter()
    for t in texts:
        for w in re.findall(r"[a-zа-яё]{3,}", str(t).lower()):
            c[w] += 1
    return [w for w, _ in c.most_common(k)]


def run_clustering(
    embeddings: np.ndarray,
    texts: List[str],
    sentiment: Optional[np.ndarray],
    random_state: int = 42,
) -> Dict[str, Any]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(embeddings)

    kmeans = KMeans(n_clusters=6, random_state=random_state, n_init=10)
    km_labels = kmeans.fit_predict(Xs)

    pca50 = PCA(n_components=min(50, Xs.shape[1]), random_state=random_state)
    X50 = pca50.fit_transform(Xs)
    db = DBSCAN(eps=1.15, min_samples=10).fit(X50)
    db_labels = db.labels_

    pca2 = PCA(n_components=2, random_state=random_state)
    xy_pca = pca2.fit_transform(Xs)

    rng = np.random.default_rng(random_state)
    n = Xs.shape[0]
    tsne_n = min(1200, n)
    tsne_idx = rng.choice(n, size=tsne_n, replace=False)
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=30, max_iter=750)
    xy_tsne_partial = tsne.fit_transform(Xs[tsne_idx])
    xy_tsne = [[float("nan"), float("nan")] for _ in range(n)]
    for i, j in enumerate(tsne_idx.tolist()):
        xy_tsne[j] = [float(xy_tsne_partial[i, 0]), float(xy_tsne_partial[i, 1])]

    def cluster_stats(labels: np.ndarray, name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        uniq = sorted(set(labels.tolist()))
        for lab in uniq:
            mask = labels == lab
            sub_texts = [texts[i] for i in np.where(mask)[0]]
            words = top_words_for_texts(sub_texts, 10)
            pos_share = None
            if sentiment is not None:
                ssub = sentiment[mask].astype(float)
                known = ~np.isnan(ssub)
                if known.any():
                    pos_share = float(np.mean(ssub[known]))
            out.append(
                {
                    "id": int(lab),
                    "name": name,
                    "size": int(mask.sum()),
                    "top_words": words,
                    "positive_share": pos_share,
                }
            )
        return out

    sent_arr = sentiment.astype(float) if sentiment is not None else None

    return {
        "kmeans_labels": km_labels.tolist(),
        "dbscan_labels": db_labels.tolist(),
        "xy_pca": xy_pca.tolist(),
        "xy_tsne": xy_tsne,
        "tsne_indices": tsne_idx.tolist(),
        "kmeans_stats": cluster_stats(km_labels, "kmeans"),
        "dbscan_stats": cluster_stats(db_labels, "dbscan"),
    }
