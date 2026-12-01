# Prédiction des charges d'assurance (`charges`)

> **Statut :** Template à compléter au fil des 3 semaines du brief.

## Contexte

Dans le cadre d'une mission d'analytique pour un assureur, ce projet vise à prédire les charges médicales individuelles (`charges`) à partir de variables démographiques et de santé (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) issues du dataset Kaggle (~1338 lignes), afin d'améliorer l'estimation des risques et la tarification.

## Objectifs

- **Qualité des données & transformations** : audit complet, nettoyage, encodage et mise à l'échelle justifiés.
- **Modélisation linéaire rigoureuse** : baseline interprétable puis optimisation par régularisation et validation croisée.
- **Reproductibilité** : pipeline scikit-learn unifié, graine aléatoire fixe (`seed`), environnement et commandes documentés.
- **Restitution métier** : interprétation des résultats, analyse d'erreurs et recommandations actionnables.

---

## Structure du projet

```text
brief_ml_numpy_pandas/
├── app/                    # Application Streamlit (bonus)
├── data/
│   ├── raw/                # Données brutes (ex. insurance.csv)
│   └── processed/          # Données préparées / splits intermédiaires
├── models/                 # Modèles et pipelines sérialisés (.joblib)
├── notebooks/              # Notebooks EDA et modélisation
├── reports/
│   ├── figures/            # Graphiques exportés pour les présentations
│   └── slides/             # Présentations PDF (#1, #2, #3)
├── src/                    # Code source Python (préparation, entraînement, prédiction)
│   └── __init__.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Installation

1. Cloner le dépôt et se placer dans le dossier du projet :

```bash
git clone https://github.com/romainravasini-del/brief-ml-numpy-pandas.git
cd brief-ml-numpy-pandas
```

2. Créer et activer un environnement virtuel :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Installer les dépendances :

```bash
pip install -r requirements.txt
```

4. Placer le dataset Kaggle dans `data/raw/insurance.csv` *(ou documenter ici le chemin exact utilisé)*.

---

## Exécution

> **Reproductibilité :** graine aléatoire fixée à `RANDOM_STATE = 42` *(à confirmer selon votre implémentation)*.

### Notebooks (EDA & exploration)

```bash
jupyter notebook notebooks/
```

### Entraînement du pipeline *(à adapter selon les modules créés dans `src/`)*

```bash
python -m src.train
```

### Prédiction / Inférence *(à adapter)*

```bash
python -m src.predict
```

### Application Streamlit *(bonus, optionnel)*

```bash
streamlit run app/app.py
```

---

## Workflow Git (Git Flow)

- `main` : branche stable (versions validées / jalons hebdomadaires).
- `develop` : branche d'intégration des développements en cours.
- `feature/<nom>` : branches de travail créées depuis `develop`, puis fusionnées via Pull Request vers `develop`.

```bash
git checkout develop
git pull origin develop
git checkout -b feature/<nom-feature>
```

---

## Suivi des résultats & Métriques

### Semaine 1 — Analyse exploratoire (EDA)

<!-- À remplir à l'issue de la semaine 1 -->

**Insights métier clés (5 à 10 constats argumentés) :**
1. `[À compléter]`
2. `[À compléter]`
3. `[À compléter]`
4. `[À compléter]`
5. `[À compléter]`

**Risques identifiés (outliers, asymétrie/skewness, variables catégorielles, etc.) :**
- `[À compléter]`

---

### Semaine 2 — Data Preparation & Baseline (`LinearRegression`)

<!-- À remplir à l'issue de la semaine 2 -->

- **Décisions de préparation :** `[À compléter : split, encodage, scaling, gestion des valeurs manquantes]`

| Modèle | Split / Seed | MAE | RMSE | R² | Commentaires |
| :--- | :--- | :---: | :---: | :---: | :--- |
| LinearRegression (Baseline) | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` |

**Analyse des erreurs & pistes d'amélioration :**
- `[À compléter : exemples d'erreurs fortes, segments sous-estimés/surestimés, idées de features]`

---

### Semaine 3 — Pipeline & Optimisation des modèles

<!-- À remplir à l'issue de la semaine 3 -->

- **Architecture du pipeline :** `[À compléter : ColumnTransformer, hyperparamètres testés, validation croisée]`

| Modèle | Score CV (`[métrique]`) | MAE (Test) | RMSE (Test) | R² (Test) | Points forts / Points faibles |
| :--- | :---: | :---: | :---: | :---: | :--- |
| LinearRegression | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` |
| Ridge (`alpha=...`) | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` |
| Lasso (`alpha=...`) | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` |
| ElasticNet *(optionnel)* | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` | `[À compléter]` |

**Recommandation finale métier :**
- `[À compléter : modèle retenu, compromis performance/simplicité/interprétabilité, usage pour la tarification]`

---

## Limites & Pistes d'amélioration

<!-- À remplir en fin de projet -->

- `[À compléter : limites du modèle linéaire, hétéroscédasticité, variables absentes du dataset, etc.]`
- `[À compléter : prochaines étapes / roadmap]`

---

## Livrables

- [ ] Code source versionné sur Git (branches & commits propres)
- [ ] Notebook(s) EDA et modélisation structurés
- [ ] Pipeline scikit-learn complet + modèle exporté (`models/*.joblib`) + script de chargement
- [ ] `README.md` complété (installation, exécution, résultats)
- [ ] Tableau comparatif et analyse d'erreurs documentés
- [ ] Slides PDF #1 (Semaine 1 — EDA)
- [ ] Slides PDF #2 (Semaine 2 — Data Prep & Baseline)
- [ ] Slides PDF #3 (Semaine 3 — Pipeline & Optimisation)
- [ ] *(Bonus)* Application Streamlit
