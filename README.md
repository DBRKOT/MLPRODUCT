# Review ML — практическая работа №10

## Где что по заданиям (3 / 4 / 5)

### Датасет из интернета
- **Excel**: `data/reviews_dataset.xlsx`
- **SQLite**: `data/reviews.db`
- Источник (URL) фиксируется в `data/dataset_source.txt`
- Генерация/скачивание: `python -m review_ml.prepare_data`

### На оценку 3
- **Функция “позитивный/негативный + % уверенности”**: `review_ml/utils.py` → `predict_sentiment`
- **Топ товаров по доле позитива**: `review_ml/db.py` → `top_products_by_positive_share`
- **5 самых частых слов в негативных**: `review_ml/db.py` → `top_negative_words`
- **Отчёт-картинка**: `python -m review_ml.generate_report` → `student_report.png`

### На оценку 4
- **Веб-форма оставить отзыв + рейтинг 1–5**: `review_ml/templates/index.html` → `POST /review` (`review_ml/app.py`)
- **Хранение в SQLite**: `review_ml/db.py` (таблица `reviews`)
- **Статистика (средний рейтинг, облако слов, графики)**: главная `/` и страница `/products`
- **Персональные рекомендации (user-based CF)**: `review_ml/recommender.py`, показ на `/`

### На оценку 5
- **5 моделей + GridSearchCV**: `review_ml/train_models.py` (LR, RF, XGB, MLP, CatBoost)
- **SentenceTransformer**: `review_ml/train_models.py`
- **Кластеризация KMeans/DBSCAN + визуализация**: `review_ml/clustering_utils.py`, веб `/clusters`
- **Логирование всех запросов**: `app.log`, веб `/admin/logs?key=...`
- **Unit-тесты (pytest)**: `tests/test_review_ml.py`

## Как запустить

1) Подготовить данные:

```bash
python -m review_ml.prepare_data
```

2) Обучить модели (создаст `artifacts/pipeline.joblib`):

```bash
python -m review_ml.train_models
```

3) Запустить веб:

```bash
flask --app review_ml.app:create_app run
```

