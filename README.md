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
1. **Tabagisme (`smoker`) :** facteur n°1 — les fumeurs (~20,5 % des assurés) ont des charges moyennes de `32 050 $` contre `8 434 $` pour les non-fumeurs (~3,8× plus ; médianes `34 456 $` vs `7 345 $`).
2. **Âge (`age`) :** hausse régulière des charges avec l'âge (`r = 0,30` au global), relation linéaire plus marquée chez les non-fumeurs (`r = 0,63`) que chez les fumeurs (`r = 0,37`).
3. **Interaction `smoker × bmi` :** corrélation globale faible (`r = 0,20`), mais très forte chez les fumeurs (`r = 0,81`) contre quasi nulle chez les non-fumeurs (`r = 0,08`), avec un net décrochage à partir de `bmi > 30`.
4. **Nombre d'enfants (`children`) :** impact linéaire très faible (`r = 0,07`) ; médianes non monotones et effectifs faibles pour 4–5 enfants (`25` et `18` assurés).
5. **Sexe (`sex`) :** répartition équilibrée (~50,5 % hommes / ~49,5 % femmes) ; médianes quasi identiques (`9 370 $` vs `9 413 $`), léger écart (~11 %) sur les moyennes.
6. **Région (`region`) :** effectifs équilibrés (`324` à `364` assurés) et distributions largement chevauchantes (`southeast` plus élevé en moyenne à `14 735 $`, `northeast` en médiane à `10 058 $`).

**Risques identifiés (outliers, asymétrie/skewness, variables catégorielles, etc.) :**
- **Qualité des données :** aucune valeur manquante, `1` doublon exact supprimé (`1 338` → `1 337` lignes dans `df_clean`).
- **Asymétrie (`skewness`) de `charges` :** `1,52` (forte asymétrie à droite) ; la transformation `np.log1p(charges)` ramène le skewness à `-0,09` (piste à tester en Semaine 2).
- **Outliers (méthode IQR) :** `139` valeurs atypiques hautes sur `charges` (`> 34 489 $`, soit `10,4 %`) et `9` sur `bmi` (`> 47,32`, soit `0,7 %`) — profils réels à ne pas supprimer automatiquement.
- **Variables catégorielles & interactions :** encodage requis (`OneHotEncoder` sur `sex`, `smoker`, `region`) et interaction `smoker × bmi` à tester lors de la modélisation.

---

### Semaine 2 — Data Preparation & Baseline (`LinearRegression`)

<!-- À remplir à l'issue de la semaine 2 -->

- **Décisions de préparation :** Nos choix se sont portés sur des décisions bien distinctes:
  - Le choix de ne pas utiliser les valeurs manquantes car il n'y en a aucune.
  - Réutiliser la data de semaine 1 qui était déjà nettoyée.
  - Réaliser un split train/test de 20% du jeu de données.
  - Le problème étant d'estimer le coût des polices d'assurances, il est nécessaire d'encoder les variables catégorielles (`OneHotEncoder`) et de mettre à l'échelle les variables numériques (`StandardScaler`).



| Modèle | Split / Seed | MAE | RMSE | R² | Commentaires |
| :--- | :--- | :---: | :---: | :---: | :--- |
| LinearRegression (Baseline) | 80/20 (`1 069` / `268`), `seed=42` | `4 177 $` | `5 956 $` | `0.8069` | Bonne généralisation sans overfitting, fortes sous-estimations sur les fumeurs obèses (`BMI ≥ 30`). |
| LinearRegression (`log1p(charges)`) | 80/20 (`1 069` / `268`), `seed=42` | `3 756 $` | `7 197 $` | `0.7181` | Améliore la `MAE` sur la majorité des profils mais dégrade `RMSE` / `R²` sur les hauts montants via `expm1`. |
| LinearRegression + FE (`smoker×bmi`, `age²`) *(Bonus)* | 80/20 (`1 069` / `268`), `seed=42` | `2 887 $` | `4 586 $` | `0.8856` | Corrige le biais sur les fumeurs obèses (`MAE` réduite de `9 262 $` à `4 537 $`) et exporté pour le simulateur Streamlit. |

**Analyse des erreurs & pistes d'amélioration :**
- Les erreurs fortes :
  On peut constater que les 10 plus fortes erreurs comportent des profils assez variés et dont 4 sont des fumeurs en situation d'obésité.
  Les non-fumeurs représentent donc une majorité des erreurs (6/10) mais cela peut s'expliquer par des coûts ponctuels et imprévisibles (ex : accidents du travail, hospitalisation longue, accouchement (15000$ en moyenne aux Etats Unis)).
  Même si majoritairement les profils de fumeurs se retrouvent dans les hauts postes de dépense, ils ne sont pas majoritaires dans ce Top 10.
  Faute de pouvoir identifier des facteurs de risque additionnels dans le dataset, il semble difficile de réduire ces erreurs.

- Les segments sous-estimés ou surestimés :
  La MAE par segment montre que le modèle est précis chez les non-fumeurs (`2 017 $` pour `BMI < 30` et `3 379 $` pour `BMI ≥ 30`), mais que l'erreur explose chez les fumeurs (`8 695 $` pour `BMI < 30` et `9 262 $` pour `BMI ≥ 30`), avec des sous-estimations jusqu'à `+24 111 $` dans le Top 10.
  Ce constat nous pousse donc à envisager différentes approches pour corriger ces biais :
  - Les limites du modèle linéaire :
    Le modèle actuel ne permet pas de prendre en compte les relations non-linéaires entre les variables.
    Pour garder cette approche linéaire sans toucher directement à notre modèle, on va créer les relations non-linéaires et les features avec le Feature Engineering grâce à l'interaction `smoker × bmi` et aux termes polynomiaux.
  - Appliquer les pénalités :
    Pour éviter l'overfitting, on va appliquer des pénalités sur les coefficients de notre modèle grâce à Ridge et Lasso. Cela permettra aussi de réduire l'impact des variables les moins importantes.

    
    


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
- [x] *(Bonus)* Application Streamlit (`app/app.py` + `app/pages/1_Prediction.py`)
