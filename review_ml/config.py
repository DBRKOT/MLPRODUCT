import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EXCEL_PATH = DATA_DIR / "reviews_dataset.xlsx"
DB_PATH = DATA_DIR / "reviews.db"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
EMB_PATH = ARTIFACTS_DIR / "embeddings.npy"
ARTIFACT_PATH = ARTIFACTS_DIR / "pipeline.joblib"
METRICS_JSON = ARTIFACTS_DIR / "metrics_comparison.json"
CLUSTER_JSON = ARTIFACTS_DIR / "clustering.json"
LOG_FILE = BASE_DIR / "app.log"
ADMIN_KEY = os.environ.get("REVIEW_ML_ADMIN_KEY", "dev_admin_key")

# Ограничение размера для ускорения обучения на обычном ПК (всё равно >> 200 записей)
MAX_TRAIN_ROWS = int(os.environ.get("REVIEW_ML_MAX_ROWS", "6000"))

SENTENCE_MODEL_NAME = os.environ.get(
    "REVIEW_ML_SENTENCE_MODEL", "all-MiniLM-L6-v2"
)
