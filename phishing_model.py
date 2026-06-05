"""
phishing_model.py
-----------------
Модель Random Forest для обнаружения фишинговых писем.
Датасет: email_phishing_data.csv (524 846 строк, только числовые признаки)

Колонки датасета:
  num_words            — количество слов
  num_unique_words     — уникальных слов
  num_stopwords        — стоп-слов
  num_links            — ссылок
  num_unique_domains   — уникальных доменов
  num_email_addresses  — email-адресов
  num_spelling_errors  — ошибок правописания
  num_urgent_keywords  — срочных ключевых слов
  label                — 0 = легитимное, 1 = фишинг
"""

import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

MODEL_PATH    = Path(__file__).parent / "phishing_model.pkl"
METADATA_PATH = Path(__file__).parent / "model_metadata.pkl"

# Строго фиксированный список признаков датасета
FEATURE_COLS = [
    "num_words",
    "num_unique_words",
    "num_stopwords",
    "num_links",
    "num_unique_domains",
    "num_email_addresses",
    "num_spelling_errors",
    "num_urgent_keywords",
]
LABEL_COL = "label"


# ══════════════════════════════════════════════════════════════════════════════
# Обучение
# ══════════════════════════════════════════════════════════════════════════════

def train_model(
    csv_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Загружает датасет, обучает Random Forest, сохраняет модель.
    Возвращает словарь с метриками.
    """
    df = pd.read_csv(csv_path)

    # Проверяем наличие нужных колонок
    missing = [c for c in FEATURE_COLS + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"В файле не найдены колонки: {missing}. "
                         f"Доступные колонки: {list(df.columns)}")

    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL])
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    X = df[FEATURE_COLS]
    y = df[LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Датасет сильно несбалансирован (98.7% vs 1.3%) — используем class_weight
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=5,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # feature importances
    importances = pipeline.named_steps["clf"].feature_importances_
    feat_imp = dict(zip(FEATURE_COLS, importances.round(4).tolist()))

    metrics = {
        "accuracy":              round(accuracy_score(y_test, y_pred), 4),
        "roc_auc":               round(roc_auc_score(y_test, y_proba), 4),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Legitimate", "Phishing"]
        ),
        "confusion_matrix":      confusion_matrix(y_test, y_pred).tolist(),
        "feature_importances":   feat_imp,
        "feature_cols":          FEATURE_COLS,
        "label_col":             LABEL_COL,
        "n_train":               len(X_train),
        "n_test":                len(X_test),
        "phishing_rate":         round(float(y.mean()), 4),
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metrics, f)

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# Загрузка
# ══════════════════════════════════════════════════════════════════════════════

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Модель не найдена. Обучите её сначала.")
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    meta = {}
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "rb") as f:
            meta = pickle.load(f)
    return pipeline, meta


# ══════════════════════════════════════════════════════════════════════════════
# Предсказание для одного письма
# ══════════════════════════════════════════════════════════════════════════════

def predict_single(features: dict) -> dict:
    """
    Принимает словарь с признаками одного письма.
    Пример: {
        "num_words": 120,
        "num_unique_words": 80,
        "num_stopwords": 40,
        "num_links": 3,
        "num_unique_domains": 2,
        "num_email_addresses": 1,
        "num_spelling_errors": 5,
        "num_urgent_keywords": 2,
    }
    Возвращает: label, phishing_prob, legitimate_prob
    """
    pipeline, _ = load_model()
    row = pd.DataFrame([{col: features.get(col, 0) for col in FEATURE_COLS}])

    label = int(pipeline.predict(row)[0])
    proba = pipeline.predict_proba(row)[0]

    return {
        "label":           label,
        "phishing_prob":   round(float(proba[1]), 4),
        "legitimate_prob": round(float(proba[0]), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Батч-предсказание
# ══════════════════════════════════════════════════════════════════════════════

def predict_batch(df_input: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает DataFrame с колонками признаков.
    Возвращает DataFrame с добавленными колонками phishing_prob, legitimate_prob, verdict.
    """
    pipeline, _ = load_model()

    # Заполняем отсутствующие колонки нулями
    for col in FEATURE_COLS:
        if col not in df_input.columns:
            df_input[col] = 0

    X = df_input[FEATURE_COLS]
    probas = pipeline.predict_proba(X)

    result = df_input.copy().reset_index(drop=True)
    result["phishing_prob"]  = probas[:, 1].round(4)
    result["legitimate_prob"] = probas[:, 0].round(4)
    return result
