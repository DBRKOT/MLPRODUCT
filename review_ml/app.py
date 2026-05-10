"""
Flask: отзывы, тональность, рекомендации, сравнение моделей, кластеры, логи.

Соответствие требованиям:
- **веб-форма отзыва**: `POST /review` (сохранение в SQLite)
- **user_id в cookies/сессии**: `_ensure_user()`
- **тональность + % уверенности**: главная `/` (использует `predict_sentiment`)
- **рекомендации**: главная `/` (user-based CF)
- **визуализация и аналитика**: графики на `/`, статистика на `/products`
- **прогноз отзывов**: главная `/` (LinearRegression по лагам 1..3)
- **сравнение моделей**: `/models`
- **кластеризация**: `/clusters`
- **логирование**: `app.log`, просмотр `/admin/logs`
"""

from __future__ import annotations

import json
import joblib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from review_ml.config import (
    ADMIN_KEY,
    ARTIFACT_PATH,
    CLUSTER_JSON,
    LOG_FILE,
    METRICS_JSON,
)
from review_ml.data_loader import rating_to_sentiment
from review_ml.db import (
    fetch_all_reviews,
    init_db,
    insert_user_review,
    top_negative_words,
    top_products_by_positive_share,
)
from review_ml.recommender import recommend_for_user
from review_ml.timeseries import forecast_next_days
from review_ml.utils import mask_name, mask_phone, predict_sentiment

app = Flask(__name__)
app.secret_key = "review_ml_dev_secret_change_in_production"

_EMBEDDER = None
_ARTIFACT: Optional[Dict[str, Any]] = None
_BEST_NAME: Optional[str] = None
_BEST_CLF = None
_ARTIFACT_MTIME: Optional[float] = None


def _ensure_user() -> int:
    uid = session.get("user_id")
    if uid is None:
        uid = int(uuid.uuid4().int % (10**9))
        session["user_id"] = uid
    return int(uid)


@app.route("/session/new_user", methods=["GET", "POST"])
def new_session_user():
    """Сброс user_id в сессии — для демо «другой пользователь» (задание: ID в cookies/сессии, не обязательный логин)."""
    session.pop("user_id", None)
    _ensure_user()
    return redirect(url_for("index"))


def _log_line(action: str, result: str, status: int) -> None:
    uid = session.get("user_id", "-")
    line = f"{datetime.utcnow().isoformat()}Z\tuser={uid}\t{request.method} {request.path}\taction={action}\tresult={result}\tstatus={status}\n"
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)


@app.after_request
def _after(resp):
    try:
        _log_line(action=request.endpoint or "-", result=str(resp.status_code), status=resp.status_code)
    except Exception:
        pass
    return resp


def load_ml() -> bool:
    """Подхватывает artifacts/pipeline.joblib; при появлении файла после старта — перезагружает."""
    global _EMBEDDER, _ARTIFACT, _BEST_NAME, _BEST_CLF, _ARTIFACT_MTIME
    if not ARTIFACT_PATH.exists():
        return False
    try:
        mtime = ARTIFACT_PATH.stat().st_mtime
    except OSError:
        return False
    if _BEST_CLF is not None and _ARTIFACT_MTIME == mtime:
        return True
    try:
        from sentence_transformers import SentenceTransformer

        _ARTIFACT = joblib.load(ARTIFACT_PATH)
        _BEST_NAME = str(_ARTIFACT.get("best_model_name"))
        _EMBEDDER = SentenceTransformer(str(_ARTIFACT.get("sentence_model_name")))
        _BEST_CLF = _ARTIFACT["classifiers"][_BEST_NAME]
        _ARTIFACT_MTIME = mtime
        return True
    except Exception as exc:
        # не молчим: запишем причину в app.log, чтобы было видно, почему UI пишет "не найдено"
        try:
            _log_line(action="load_ml", result=f"error:{type(exc).__name__}:{exc}", status=500)
        except Exception:
            pass
        return False


@app.route("/")
def index():
    _ensure_user()
    phrase = request.args.get("q", "")
    ml_ok = load_ml() and (_BEST_CLF is not None) and (_EMBEDDER is not None)
    pred_label, pred_conf = "", 0.0
    if ml_ok and _EMBEDDER is not None and _BEST_CLF is not None and str(phrase).strip():
        pred_label, pred_conf = predict_sentiment(phrase, _BEST_CLF, _EMBEDDER)
    df = fetch_all_reviews()

    recs = recommend_for_user(df, _ensure_user(), top_n=5) if len(df) else []
    forecast = forecast_next_days(df, horizon=3) if len(df) else []

    rating_fig = None
    if len(df):
        fig = px.histogram(df, x="rating", nbins=5, title="Распределение оценок")
        rating_fig = fig.to_html(full_html=False, include_plotlyjs="cdn")

    daily = None
    if len(df) and "date" in df.columns:
        d = df.copy()
        d["day"] = pd.to_datetime(d["date"]).dt.date
        g = d.groupby("day").size().reset_index(name="c")
        fig2 = px.line(g, x="day", y="c", title="Динамика отзывов по дням", markers=True)
        daily = fig2.to_html(full_html=False, include_plotlyjs=False)

    wc_img = None
    if len(df):
        try:
            from wordcloud import WordCloud
            import io
            import base64

            text = " ".join(df["text"].astype(str).tolist()[:3000])
            wc = WordCloud(width=900, height=400, background_color="white").generate(text)
            buf = io.BytesIO()
            wc.to_image().save(buf, format="PNG")
            wc_img = base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            wc_img = None

    return render_template(
        "index.html",
        ml_ok=ml_ok,
        phrase=phrase,
        pred_label=pred_label,
        pred_conf=pred_conf,
        recs=recs,
        forecast=forecast,
        rating_fig=rating_fig,
        daily_fig=daily,
        wc_img=wc_img,
    )


@app.route("/review", methods=["POST"])
def add_review():
    _ensure_user()
    text = request.form.get("text", "")
    rating = int(request.form.get("rating", "3"))
    product = request.form.get("product", "General")
    uid = int(session["user_id"])
    uname = request.form.get("user_name", f"user_{uid}")
    phone = request.form.get("phone", "+79000000000")
    sent = None
    if load_ml() and _EMBEDDER and _BEST_CLF:
        _, _c = predict_sentiment(text, _BEST_CLF, _EMBEDDER)
        # сохраняем дискретную тональность по рейтингу + для нейтраля None
        sent = rating_to_sentiment(rating)
    insert_user_review(text, rating, product, uid, uname, phone, sent)
    return redirect(url_for("index"))


@app.route("/products")
def products():
    df = fetch_all_reviews()
    stats = (
        df.groupby("product")
        .agg(avg_rating=("rating", "mean"), n=("rating", "size"))
        .reset_index()
        .sort_values("n", ascending=False)
    )
    pos_share = top_products_by_positive_share(df, min_reviews=3)
    neg_words = top_negative_words(df, k=5) if len(df) else []
    return render_template(
        "products.html", stats=stats, pos_share=pos_share, neg_words=neg_words
    )


@app.route("/models")
def models_page():
    if not Path(METRICS_JSON).exists():
        return render_template("models.html", rows=[], rocs=[])
    rows = json.loads(Path(METRICS_JSON).read_text(encoding="utf-8"))
    rocs = []
    for r in rows:
        roc = r.get("roc_tuned") or {}
        if roc.get("fpr") and roc.get("tpr"):
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=roc["fpr"],
                    y=roc["tpr"],
                    mode="lines",
                    name=r["model"],
                )
            )
            fig.update_layout(
                title=f"ROC — {r['model']} (AUC={roc.get('auc')})",
                xaxis_title="FPR",
                yaxis_title="TPR",
                height=360,
            )
            rocs.append(fig.to_html(full_html=False, include_plotlyjs=(len(rocs) == 0)))
    best = max(rows, key=lambda x: float(x.get("after", {}).get("f1", 0.0)))
    return render_template(
        "models.html",
        rows=rows,
        rocs=rocs,
        best_model=best.get("model"),
        best_f1=float(best.get("after", {}).get("f1", 0.0)),
    )


@app.route("/clusters")
def clusters_page():
    if not Path(CLUSTER_JSON).exists():
        return render_template("clusters.html", fig_html=None, method="kmeans")
    pack = json.loads(Path(CLUSTER_JSON).read_text(encoding="utf-8"))
    method = request.args.get("method", "kmeans")
    labels = pack["kmeans_labels"] if method == "kmeans" else pack["dbscan_labels"]
    xy = pack["xy_pca"]
    dfv = pd.DataFrame(
        {"x": [p[0] for p in xy], "y": [p[1] for p in xy], "cluster": [str(c) for c in labels]}
    )
    fig = px.scatter(
        dfv,
        x="x",
        y="y",
        color="cluster",
        title="Кластеры (PCA-2D)",
        height=700,
        opacity=0.65,
    )
    fig_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    stats = pack["kmeans_stats"] if method == "kmeans" else pack["dbscan_stats"]
    return render_template(
        "clusters.html",
        fig_html=fig_html,
        method=method,
        stats=stats,
    )


@app.route("/api/cluster_samples")
def cluster_samples():
    if not Path(CLUSTER_JSON).exists():
        return jsonify({"samples": []})
    pack = json.loads(Path(CLUSTER_JSON).read_text(encoding="utf-8"))
    method = request.args.get("method", "kmeans")
    cid = int(request.args.get("id", "0"))
    labels = pack["kmeans_labels"] if method == "kmeans" else pack["dbscan_labels"]
    texts = pack.get("texts_truncated") or []
    samples = [texts[i] for i, lab in enumerate(labels) if int(lab) == cid][:12]
    return jsonify({"samples": samples})


@app.route("/admin/logs")
def admin_logs():
    key = request.args.get("key", "")
    if key != ADMIN_KEY:
        return "Нужен параметр ?key=ADMIN_KEY (см. review_ml.config)", 403
    if not Path(LOG_FILE).exists():
        return render_template("admin_logs.html", lines=[])
    lines = Path(LOG_FILE).read_text(encoding="utf-8", errors="ignore").splitlines()
    lines = lines[-50:][::-1]
    return render_template("admin_logs.html", lines=lines)

@app.route("/debug/ml")
def debug_ml():
    """Мини-диагностика: видит ли сервер pipeline.joblib и загружена ли модель."""
    ok = load_ml()
    return jsonify(
        {
            "artifact_path": str(ARTIFACT_PATH),
            "artifact_exists": ARTIFACT_PATH.exists(),
            "ml_loaded": bool(_BEST_CLF is not None),
            "best_model_name": _BEST_NAME,
            "load_ml_returned": ok,
        }
    )


@app.before_request
def _boot_ml_once():
    if not getattr(app, "_db_ready", False):
        init_db()
        app._db_ready = True  # type: ignore[attr-defined]
    # После обучения не обязательно перезапускать Flask: подхватим новый pipeline.joblib
    load_ml()


def create_app():
    """Фабрика для gunicorn / flask --app review_ml.app:create_app"""
    if not getattr(app, "_db_ready", False):
        init_db()
        app._db_ready = True  # type: ignore[attr-defined]
    load_ml()
    return app


if __name__ == "__main__":
    app.run(debug=True, port=5000)
