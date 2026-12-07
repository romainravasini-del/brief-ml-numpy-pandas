"""Entraînement et évaluation du modèle Baseline (LinearRegression)."""

from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.data_prep import (
    RANDOM_STATE,
    build_preprocessor,
    load_and_clean_data,
    split_data,
)

MODEL_PATH = Path("models/baseline_linear_regression.joblib")


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcule les métriques MAE, RMSE et R²."""
    # TODO: Calculer mean_absolute_error, root_mean_squared_error et r2_score
    # TODO: Retourner un dictionnaire {"mae": ..., "rmse": ..., "r2": ...}
    raise NotImplementedError


def train_baseline(save_path: Path = MODEL_PATH) -> Pipeline:
    """Entraîne le pipeline baseline et sauvegarde le modèle."""
    # TODO: Charger et nettoyer les données avec load_and_clean_data()
    # TODO: Séparer train / test avec split_data()
    # TODO: Construire le Pipeline(steps=[("preprocessor", ...), ("model", LinearRegression())])
    # TODO: Entraîner sur (X_train, y_train)
    # TODO: Évaluer sur train et test (afficher MAE, RMSE, R²)
    # TODO: Sauvegarder le pipeline avec joblib.dump(pipeline, save_path)
    # TODO: Retourner le pipeline entraîné
    raise NotImplementedError


if __name__ == "__main__":
    train_baseline()
