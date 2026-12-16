from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Explications données par le modèle", layout="wide")
st.title("Simulation & Prédiction des dépenses de santé")
st.markdown("---")

MODEL_PATH = Path("models/baseline_linear_regression.joblib")
RMSE_MODEL = 4586.0  


@st.cache_resource
def load_model(path: Path = MODEL_PATH):
    """Charge le pipeline scikit-learn sauvegardé."""
    if not path.exists():
        st.warning("Le modèle précisé est introuvable");
        st.stop();
    return joblib.load(path)

model = load_model()
feature_names=model.named_steps["preprocessor"].get_feature_names_out()
coefs=model.named_steps["model"].coef_
df_coefs=pd.DataFrame({"feature_names":feature_names,"coefs":coefs, "importance":np.abs(coefs)}).sort_values("importance",ascending=False)

# ---------------------------------------------------------------------------
# 1. Features Importantes
# ---------------------------------------------------------------------------
st.subheader("Importance des variables (en valeur absolue)")
st.bar_chart(df_coefs.set_index("feature_names")["importance"])

# ---------------------------------------------------------------------------
# 2. Coéfficients 
# ---------------------------------------------------------------------------
st.subheader("Détail des coefficients du modèle")
st.dataframe(df_coefs[["feature_names", "coefs"]], hide_index=True)
# ---------------------------------------------------------------------------
# 3. Limites
# ---------------------------------------------------------------------------
st.subheader("Limites du modèle")
st.warning("La 1ère limite: Le manque de données, il manque des variables clés permettant d'affiner le modèle. Par exemple: les antécédants médicaux, les types de pathologies, l'hygiène de vie ...")
st.warning("La 2ème limite: Le modèle rentre dans les limites du modèle linéaire, c'est à dire que les interactions entre variables sont forcées et non intégrées nativement.")
st.warning("La 3ème limite: La logique métier rentre en compte dans notre modèle mais elle est limitée par le manque d'informations sur l'utilisation de notre modèle prédictif." )
st.warning("Conclusions: En l'absence de variables complémentaires, nous pouvons dégager un axe fumeur/obésité/age qui permet de tirer des conclusions générales mais ceci n'est pas suffisant pour faire une estimation précise de ce que coûte réellement un assuré")
st.warning("Toutefois, nous constatons que notre modèle approche les 90 % de précision, nous pouvons donc affirmer que les bases de notre sont solides et précises et que les axes d'amélioration (notamment de nouvelles variables) permettront d'affiner les prédictions et d'en tirer de vraies conclusions.")