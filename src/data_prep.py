"""Préparation des données : chargement, nettoyage, split et préprocesseur."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2

NUM_FEATURES = ["age", "bmi", "children"]
CAT_FEATURES = ["sex", "smoker", "region"]
TARGET_COL = "charges"


def load_and_clean_data(path: str | Path = "data/raw/insurance.csv") -> pd.DataFrame:
    """Charge le dataset brut et applique le nettoyage décidé en Semaine 1."""
    # TODO: Charger le CSV avec pandas
    # TODO: Supprimer les doublons exacts (drop_duplicates)
    # TODO: Retourner le DataFrame nettoyé
    raise NotImplementedError


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les features X et la cible y en jeux d'entraînement et de test."""
    # TODO: Séparer X (features) et y (TARGET_COL)
    # TODO: Utiliser train_test_split avec test_size et random_state
    #       (optionnel : stratifier par smoker ?)
    # TODO: Retourner X_train, X_test, y_train, y_test
    raise NotImplementedError


def build_preprocessor(
    num_features: list[str] = NUM_FEATURES,
    cat_features: list[str] = CAT_FEATURES,
) -> ColumnTransformer:
    """Construit le ColumnTransformer pour l'encodage et la mise à l'échelle."""
    # TODO: Configurer StandardScaler() pour num_features
    # TODO: Configurer OneHotEncoder(handle_unknown="ignore", drop="first") pour cat_features
    # TODO: Assembler avec ColumnTransformer et le retourner
    raise NotImplementedError
