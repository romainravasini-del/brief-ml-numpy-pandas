"""Entraînement et évaluation du modèle Baseline (LinearRegression)."""

from pathlib import Path
import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from src.data_prep import (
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
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor_fe = build_preprocessor(X_train, X_test)

    

# Création d'un Pipeline pour automatiser le processus de notre modèle
    model_multiple = Pipeline(steps=[
        ("preprocessor", preprocessor_fe),
        ("model", LinearRegression()),
        ])

# Entraînement du modèle
    model_multiple.fit(X_train, y_train)

# Evaluation du modèle
    evaluate_model(y_train, model_multiple.predict(X_train))
    evaluate_model(y_test, model_multiple.predict(X_test))

# Récupération des composants du modèle
    reg = model_multiple.named_steps["model"]
    feature_names = model_multiple.named_steps["preprocessor"].get_feature_names_out()

    print(f"Train : {X_train.shape[0]} charges en $")
    print(f"Test  : {X_test.shape[0]} charges en $")
    print(f"Features encodées : {len(feature_names)}")
    print("✓ Modèle de régression multiple entraîné !")
    print("\n" + "=" * 70)
    print("COEFFICIENTS DU MODÈLE")
    print("=" * 70)
    print(f"\nIntercept (β₀) : {reg.intercept_:,.2f}$")
    print("\nCoefficients des features :")

# Calcul des coefficients pour chaque colonne
    for feature, coef in zip(feature_names, reg.coef_):
        print(f"  β_{feature:24} : {coef:10,.2f}$")

# Création d'un nouveau dictionnaire avec le nom des colonnes et leur coefficient calculé
    coefs = dict(zip(feature_names, reg.coef_))

    print("\nInterprétation (toutes choses égales par ailleurs) :")
    print(f"   • +1 écart-type d'âge        → {coefs['num__age']:+,.0f}$")
    print(f"   • +1 écart-type de BMI       → {coefs['num__bmi']:+,.0f}$")
    print(f"   • +1 écart-type d'enfants    → {coefs['num__children']:+,.0f}$")
    print(f"   • Homme (vs femme)           → {coefs['cat__sex_male']:+,.0f}$")
    print(f"   • Fumeur (vs non)            → {coefs['cat__smoker_yes']:+,.0f}$")
    print(f"   • Régions (vs northeast) : NW {coefs['cat__region_northwest']:+,.0f}$ | SE {coefs['cat__region_southeast']:+,.0f}$ | SW {coefs['cat__region_southwest']:+,.0f}$")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_multiple, save_path)
    return model_multiple


BEST_MODEL_PATH = Path("models/best_model.joblib")

def optimize_models(save_path: Path = BEST_MODEL_PATH) -> tuple[Pipeline, pd.DataFrame]:
    """Compare LinearRegression, Ridge, Lasso (et ElasticNet) par CV et sauvegarde le meilleur."""
    # 1. Charger les données et séparer X_train, X_test, y_train, y_test
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_data(df)
    preprocessor = build_preprocessor(X_train, X_test)

    # 2. Définir la grille d'hyperparamètres pour Ridge, Lasso (et optionnellement ElasticNet)
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    models_config = {
         "LinearRegression": (LinearRegression(), {}),
         "Ridge": (Ridge(), {"model__alpha": alphas}),
         "Lasso": (Lasso(max_iter=10000), {"model__alpha": alphas}),
         "ElasticNet": (ElasticNet(max_iter=10000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]}),
    }

    # 3. Boucle d'optimisation (GridSearchCV sur chaque modèle)
    results = []
    best_model = None
    best_rmse = float("inf")

    mlflow.set_experiment("insurance_charges")

    for name, (estimator, params) in models_config.items():
        with mlflow.start_run(run_name=name):
            # Assembler le Pipeline avec preprocessor et estimator
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

            # Configurer GridSearchCV
            grid = GridSearchCV( pipe, param_grid=params, cv=5, scoring="neg_root_mean_squared_error")
            grid.fit(X_train, y_train)

            # Récupérer le meilleur pipeline et évaluer sur X_test
            candidate = grid.best_estimator_
            metrics = evaluate_model(y_test, candidate.predict(X_test))
            cv_rmse = -grid.best_score_

            mlflow.log_param("model_name", name)
            mlflow.log_params(grid.best_params_)

            mlflow.log_metrics({
                "cv_rmse": cv_rmse,
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "test_r2": metrics["r2"],
            })
            mlflow.sklearn.log_model(candidate, name="model")

            # Ajouter les infos dans results et mettre à jour best_model si metrics["rmse"] < best_rmse
            results.append({"model": name, "cv_rmse": cv_rmse, "best_params": grid.best_params_, **metrics})
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_model = candidate


    # 4.Créer le DataFrame comparatif trié par RMSE, sauvegarder best_model dans save_path et retourner (best_model, df_results)
    df_results = pd.DataFrame(results).sort_values("rmse")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, save_path)
    print(df_results.to_string(index=False))


    return best_model, df_results


if __name__ == "__main__":
    train_baseline()
    # Décommenter une fois optimize_models() complétée :
    optimize_models()
