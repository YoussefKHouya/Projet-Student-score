"""Entraîne les deux modèles utilisés par l'interface Streamlit.

Modèles :
1. Régression linéaire simple avec Attendance uniquement.
2. Ridge(alpha=10) avec toutes les variables encodées.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "StudentPerformanceFactors_encoded_ordinal_ohe.csv"
MODEL_PATH = BASE_DIR / "student_score_two_models.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"
TARGET = "Exam_Score"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def evaluate(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
    }


def train_and_save() -> dict:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Modèle 1 : lié à la séance 2, meilleur modèle simple du rapport.
    simple_attendance_model = LinearRegression()
    simple_attendance_model.fit(X_train[["Attendance"]], y_train)
    simple_pred = simple_attendance_model.predict(X_test[["Attendance"]])

    # Modèle 2 : modèle pratique de prédiction avec toutes les variables.
    # Ridge est retenu comme compromis stable et interprétable pour le déploiement.
    ridge_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10)),
        ]
    )
    ridge_model.fit(X_train, y_train)
    ridge_pred = ridge_model.predict(X_test)

    metadata = {
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_columns": list(X.columns),
        "models": {
            "simple_attendance": {
                "display_name": "Régression linéaire simple - Présence",
                "description": "Modèle de la séance 2 : une seule variable explicative (présence).",
                "equation": f"Exam_Score = {simple_attendance_model.intercept_:.4f} + {simple_attendance_model.coef_[0]:.4f} x Attendance",
                "metrics": evaluate(y_test, simple_pred),
            },
            "ridge_all_variables": {
                "display_name": "Ridge alpha=10 - toutes les variables",
                "description": "Modèle de déploiement : bon compromis entre performance, stabilité et interprétabilité.",
                "metrics": evaluate(y_test, ridge_pred),
            },
        },
    }

    pack = {
        "simple_attendance_model": simple_attendance_model,
        "ridge_all_variables_model": ridge_model,
        "feature_columns": list(X.columns),
        "metadata": metadata,
    }

    joblib.dump(pack, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    info = train_and_save()
    print("Modèles enregistrés dans :", MODEL_PATH)
    print(json.dumps(info["models"], indent=2, ensure_ascii=False))
