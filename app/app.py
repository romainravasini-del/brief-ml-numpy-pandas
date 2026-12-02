import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Système de prédiction des dépenses de santé",
    layout="wide",
)
st.markdown(
    "<style>[data-testid='stSidebar'] { min-width: 340px; max-width: 340px; }</style>",
    unsafe_allow_html=True,
)
st.title("Système de prédiction des dépenses de santé")
st.markdown("---")
st.sidebar.header("Menu")

@st.cache_data
def load_data():
    df = pd.read_csv("data/raw/insurance.csv").drop_duplicates()
    return df

df = load_data()

smokers = st.sidebar.multiselect(
    "Fumeur",
    options=df["smoker"].unique(),
    default=df["smoker"].unique(),
)

age_min, age_max = int(df["age"].min()), int(df["age"].max())
age_range = st.sidebar.slider("Âge", min_value=age_min, max_value=age_max, value=(age_min, age_max))

regions = st.sidebar.multiselect(
    "Région",
    options=df["region"].unique(),
    default=df["region"].unique(),
)

df_filtered = df[
    (df["smoker"].isin(smokers))
    & (df["age"].between(age_range[0], age_range[1]))
    & (df["region"].isin(regions))
]

if df_filtered.empty:
    st.warning("Aucun filtre ne correspond à votre recherche")
    st.stop()


col1, col2, col3 = st.columns(3)
col1.metric("Clients sélectionnés", len(df_filtered))
col2.metric("Dépenses moyennes", f"{df_filtered['charges'].mean():,.0f} $")
col3.metric("Dépenses médianes", f"{df_filtered['charges'].median():,.0f} $")

g1, g2 = st.columns(2)

with g1:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    sns.histplot(data=df_filtered, x="charges", kde=True, ax=ax)
    ax.set_title("Distribution des dépenses de santé")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with g2:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    sns.boxplot(data=df_filtered, x="smoker", y="charges", ax=ax)
    ax.set_title("Répartition des dépenses en fonction du statut de fumeur")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

g3, g4 = st.columns(2)

with g3:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    sns.scatterplot(data=df_filtered, x="bmi", y="charges", hue="smoker", alpha=0.7, ax=ax)
    ax.set_title("Dépenses en fonction de l'IMC et du statut de fumeur")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with g4:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    sns.scatterplot(data=df_filtered, x="age", y="charges", hue="smoker", alpha=0.7, ax=ax)
    ax.set_title("Dépenses en fonction de l'âge et du statut de fumeur")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
