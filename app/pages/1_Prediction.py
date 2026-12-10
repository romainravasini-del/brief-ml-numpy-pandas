"""Page Streamlit — Simulateur de prédiction des charges (squelette à compléter)."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Prédiction des charges", layout="wide")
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

# ---------------------------------------------------------------------------
# 1. Formulaire utilisateur
# ---------------------------------------------------------------------------
with st.form("prediction_form"):
    st.subheader("Profil de l'assuré")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Âge", min_value=18, max_value=100, value=30, step=1)
        sex = st.selectbox("Sexe", options=["female", "male"])

    with col2:
        bmi = st.number_input("IMC (BMI)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        children = st.number_input("Nombre d'enfants", min_value=0, max_value=10, value=0, step=1)

    with col3:
        smoker = st.selectbox("Fumeur", options=["no", "yes"])
        region = st.selectbox(
            "Région",
            options=["northeast", "northwest", "southeast", "southwest"],
        )

    submitted = st.form_submit_button("Estimer les charges")


# ---------------------------------------------------------------------------
# 2. Prédiction, intervalle d'erreur et explication simple
# ---------------------------------------------------------------------------
if submitted:
    

    df_predict = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker,
                "region": region,
                "age_sq": age ** 2,
                "smoker_bmi": int(smoker == "yes") * bmi,
            }
        ]
    )

    y_pred = float(model.predict(df_predict)[0])
    
    borne_basse = max(0.0, y_pred - RMSE_MODEL)
    borne_haute = y_pred + RMSE_MODEL

    
    c1, c2 = st.columns(2)
    c1.metric("Charges estimées", f"{y_pred:,.0f} $")
    c2.metric("Intervalle approximatif (± RMSE)", f"{borne_basse:,.0f} $ – {borne_haute:,.0f} $")
    st.subheader("Récapitulatif du profil")
    st.dataframe(df_predict, hide_index=True)

    st.info("Le modèle prend en considération comme facteur de risque important(jusqu'à 6 X plus élevé) les coûts liés au tabagisme uniquement")
