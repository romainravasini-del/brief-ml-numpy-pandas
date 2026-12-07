"""Chargement du modèle sauvegardé et prédiction sur de nouvelles données."""

from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path("models/baseline_linear_regression.joblib")


def load_model(model_path: Path = MODEL_PATH):
    """Charge le pipeline scikit-learn sérialisé."""
    # TODO: Vérifier que model_path existe et charger avec joblib.load
    raise NotImplementedError


def predict_charges(data: pd.DataFrame, model_path: Path = MODEL_PATH):
    """Prédit les charges médicales à partir d'un DataFrame d'entrée."""
    # TODO: Charger le modèle et retourner model.predict(data)
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: Tester une prédiction sur un exemple de profil client (DataFrame 1 ligne)
    pass
