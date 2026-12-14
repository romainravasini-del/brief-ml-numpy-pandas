"""Entraînement et évaluation du modèle Baseline (LinearRegression)."""

from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, mean_squared_error
from sklearn.pipeline import Pipeline

from src.data_prep import (
    RANDOM_STATE,
    build_preprocessor,
    load_and_clean_data,
    split_data,
)

MODEL_PATH = Path("models/baseline_linear_regression.joblib")


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcule les métriques MAE,MSE,RMSE et R²."""
    mae_train = mean_absolute_error(y_true, y_pred)
    mse_train = mean_squared_error(y_true, y_pred)
    rmse_train = root_mean_squared_error(y_true, y_pred)
    r2_train = r2_score(y_true, y_pred)

    print("\nSur l'ensemble d'entraînement :")
    print(f"  MAE  : {mae_train:,.0f}$")
    print(f"  MSE  : {mse_train:,.0f}$²")
    print(f"  RMSE : {rmse_train:,.0f}$")
    print(f"  R²   : {r2_train:.4f}")
    return {"mae": mae_train, "mse": mse_train, "rmse": rmse_train, "r2": r2_train}


def train_baseline(save_path: Path = MODEL_PATH) -> Pipeline:
    """Entraîne le pipeline baseline et sauvegarde le modèle."""
    # 1. Charger les données avec load_and_clean_data()
    df = load_and_clean_data()

    # TODO: 2. Séparer train / test avec split_data(df)
    # X_train, X_test, y_train, y_test = ___

    # TODO: 3. Construire le Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", LinearRegression())])
    # pipeline = ___

    # TODO: 4. Entraîner sur (X_train, y_train)
    # pipeline.fit(___, ___)

    # TODO: 5. Évaluer sur train et test avec evaluate_model(...)
    # print("\n--- Train ---")
    # evaluate_model(___, pipeline.predict(___))
    # print("\n--- Test ---")
    # evaluate_model(___, pipeline.predict(___))

    # TODO: 6. Créer le dossier parent et sauvegarder le pipeline avec joblib.dump(pipeline, save_path)
    # save_path.parent.mkdir(parents=True, exist_ok=True)
    # joblib.dump(___, ___)
    # return pipeline
    return


if __name__ == "__main__":
    train_baseline()
