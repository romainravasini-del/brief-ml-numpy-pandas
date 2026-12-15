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
st.warning("Commentaires à venir.")