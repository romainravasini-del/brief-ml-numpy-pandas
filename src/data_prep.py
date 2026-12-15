"""Préparation des données : chargement, nettoyage, split et préprocesseur."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2

NUM_FEATURES = ['age', 'bmi', 'children', 'age_sq', 'smoker_bmi']
CAT_FEATURES = ["sex", "smoker", "region"]
TARGET_COL = "charges"


def load_and_clean_data(path: str | Path = "data/processed/data.csv") -> pd.DataFrame:
    """Charge le dataset brut et applique le nettoyage décidé en Semaine 1."""
    try:
        data = pd.read_csv(path)
        data.info()
        data_clean = data.copy()

        # Adaptation en 'category' des colonnes ayant peu de valeurs uniques
        data_clean['sex'] = data_clean['sex'].astype('category')
        data_clean['smoker'] = data_clean['smoker'].astype('category')
        data_clean['region'] = data_clean['region'].astype('category')

        # Adaptation des colonnes ayant le type 'int64' en 'int8' (valeurs entre -128 et 127)
        data_clean['age'] = data_clean['age'].astype('int8')
        data_clean['children'] = data_clean['children'].astype('int8')

        data_clean.info()

        return data_clean
    except Exception as e:
        return e


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les features X et la cible y en jeux d'entraînement et de test."""
    try:
        # Séparation X (features) et y (TARGET_COL)
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]
        

        # Séparation des données d'entrainement et de test (avec star)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size, # 20 % des données du Dataset seront utilisé pour le test du modèle 
            random_state=random_state, # Constante de reproductibillité définie au-dessus
            stratify=X['smoker'] # Optionnel
        )

        # Création d'un tuple pour les jeux de données
        data_tuple = (X_train, X_test, y_train, y_test)
        return data_tuple
    except Exception as e:
        return e


def build_preprocessor(
        X_train_fe: pd.DataFrame,
        X_test_fe: pd.DataFrame,
        num_features: list[str] = NUM_FEATURES,
        cat_features: list[str] = CAT_FEATURES,
) -> ColumnTransformer:
    """Construit le ColumnTransformer pour l'encodage et la mise à l'échelle."""

    try:
        # Assemblage du ColumnTransformer avec StandardScaler pour les variables numériques et
        # OneHotEncoder pour les variables catégorielles
        for df_part in (X_train_fe, X_test_fe):
            df_part['age_sq'] = df_part['age'].astype('int32') ** 2
            df_part['smoker_bmi'] = (df_part['smoker']=='yes').astype(int) * df_part['bmi']

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_features),
                ("cat", OneHotEncoder(drop='first', handle_unknown="ignore"), cat_features)
            ]
        )
        return preprocessor
    except Exception as e:
        return e


if __name__ == "__main__":
    load_and_clean_data()