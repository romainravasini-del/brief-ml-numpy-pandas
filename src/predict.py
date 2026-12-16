#Programme découpé en 3 modules indépendants par principe de modularité
"""Chargement du modèle sauvegardé et prédiction sur de nouvelles données."""

from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path("models/baseline_linear_regression.joblib") #Chemin vers le fichier modèle

def load_model(model_path: Path = MODEL_PATH): #Chemin, vérification de son existence, puis chargement du modèle
    """Charge le pipeline scikit-learn sérialisé."""

    if model_path.exists():
        return joblib.load(model_path)
    else:
        raise FileNotFoundError("Modèle introuvable.")


def predict_charges(data: pd.DataFrame, model_path: Path = MODEL_PATH):
    """Prédit les charges médicales à partir d'un DataFrame d'entrée."""
    model = load_model(model_path)
    return model.predict(data)


if __name__ == "__main__":
    exemple_assure = pd.DataFrame([{
        "age": 35,
        "sex": "male",
        "bmi": 27.5,
        "children": 2,
        "smoker": "no",
        "region": "southwest",
        "smoker_bmi": 0,
        "age_sq": 1225,
    }])

    prediction = predict_charges(exemple_assure)
    print(f"Prédiction test : {prediction[0]:.2f} $") #Prédiction en dollars arrondie et affichée avec 2 chiffres après la virgule

    #Exécuter dans le terminal avec : .venv\Scripts\activate
    # Puis :  python src/predict.py