from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_score_two_models.pkl"

st.set_page_config(
    page_title="Prédiction de la note d'examen",
    page_icon="🎓",
    layout="centered",
)


@st.cache_resource
def load_models():
    if not MODEL_PATH.exists():
        from train_models import train_and_save

        train_and_save()
    return joblib.load(MODEL_PATH)


pack = load_models()
metadata = pack["metadata"]
feature_columns = pack["feature_columns"]

LOW_MED_HIGH = {"Low": 1, "Medium": 2, "High": 3}
PEER_MAP = {"Negative": 1, "Neutral": 2, "Positive": 3}
EDU_MAP = {"High School": 1, "College": 2, "Postgraduate": 3}
DISTANCE_MAP = {"Far": 1, "Moderate": 2, "Near": 3}


def build_encoded_row(values: dict) -> pd.DataFrame:
    row = {col: 0 for col in feature_columns}

    for col in [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Previous_Scores",
        "Tutoring_Sessions",
        "Physical_Activity",
    ]:
        row[col] = values[col]

    row["Parental_Involvement"] = LOW_MED_HIGH[values["Parental_Involvement"]]
    row["Access_to_Resources"] = LOW_MED_HIGH[values["Access_to_Resources"]]
    row["Motivation_Level"] = LOW_MED_HIGH[values["Motivation_Level"]]
    row["Family_Income"] = LOW_MED_HIGH[values["Family_Income"]]
    row["Teacher_Quality"] = LOW_MED_HIGH[values["Teacher_Quality"]]
    row["Peer_Influence"] = PEER_MAP[values["Peer_Influence"]]
    row["Parental_Education_Level"] = EDU_MAP[values["Parental_Education_Level"]]
    row["Distance_from_Home"] = DISTANCE_MAP[values["Distance_from_Home"]]

    for prefix, chosen in {
        "Extracurricular_Activities": values["Extracurricular_Activities"],
        "Internet_Access": values["Internet_Access"],
        "School_Type": values["School_Type"],
        "Learning_Disabilities": values["Learning_Disabilities"],
        "Gender": values["Gender"],
    }.items():
        col_name = f"{prefix}_{chosen}"
        if col_name in row:
            row[col_name] = 1

    return pd.DataFrame([row], columns=feature_columns)


st.title("🎓 Prédiction de la note d'examen")

model_labels = {
    "Régression linéaire simple — Présence": "simple_attendance",
    "Ridge α = 10 — toutes les variables": "ridge_all_variables",
}

selected_label = st.selectbox("Modèle", list(model_labels.keys()))
model_key = model_labels[selected_label]
metrics = metadata["models"][model_key]["metrics"]

with st.expander("Résumé du modèle", expanded=True):
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", f"{metrics['R2']:.4f}")
    c2.metric("RMSE", f"{metrics['RMSE']:.3f}")
    c3.metric("MAE", f"{metrics['MAE']:.3f}")

    if model_key == "simple_attendance":
        equation = metadata["models"][model_key]["equation"].replace("Attendance", "Présence")
        st.code(equation, language="text")

st.divider()

if model_key == "simple_attendance":
    attendance = st.slider("Présence (%)", min_value=60, max_value=100, value=80, step=1)

    if st.button("Prédire", type="primary"):
        X_new = pd.DataFrame({"Attendance": [attendance]})
        pred = pack["simple_attendance_model"].predict(X_new)[0]
        st.success(f"Note prédite : {pred:.2f} / 100")
else:
    col1, col2 = st.columns(2)
    with col1:
        hours_studied = st.number_input("Heures d'étude / semaine", 1, 44, 20)
        attendance = st.slider("Présence (%)", 60, 100, 80)
        sleep_hours = st.slider("Heures de sommeil / nuit", 4, 10, 7)
        previous_scores = st.slider("Notes précédentes", 50, 100, 75)
        tutoring_sessions = st.slider("Séances de tutorat / mois", 0, 8, 1)
        physical_activity = st.slider("Activité physique / semaine", 0, 6, 3)
        gender = st.selectbox("Genre", ["Male", "Female"], format_func=lambda x: "Homme" if x == "Male" else "Femme")
        school_type = st.selectbox("Type d'école", ["Public", "Private"], format_func=lambda x: "Publique" if x == "Public" else "Privée")
        internet_access = st.selectbox("Accès à Internet", ["Yes", "No"], format_func=lambda x: "Oui" if x == "Yes" else "Non")

    with col2:
        parental_involvement = st.selectbox("Implication parentale", ["Low", "Medium", "High"], index=1, format_func=lambda x: {"Low": "Faible", "Medium": "Moyenne", "High": "Élevée"}[x])
        access_to_resources = st.selectbox("Accès aux ressources", ["Low", "Medium", "High"], index=1, format_func=lambda x: {"Low": "Faible", "Medium": "Moyen", "High": "Élevé"}[x])
        motivation_level = st.selectbox("Motivation", ["Low", "Medium", "High"], index=1, format_func=lambda x: {"Low": "Faible", "Medium": "Moyenne", "High": "Élevée"}[x])
        family_income = st.selectbox("Revenu familial", ["Low", "Medium", "High"], index=1, format_func=lambda x: {"Low": "Faible", "Medium": "Moyen", "High": "Élevé"}[x])
        teacher_quality = st.selectbox("Qualité de l'enseignant", ["Low", "Medium", "High"], index=1, format_func=lambda x: {"Low": "Faible", "Medium": "Moyenne", "High": "Élevée"}[x])
        peer_influence = st.selectbox("Influence des pairs", ["Negative", "Neutral", "Positive"], index=1, format_func=lambda x: {"Negative": "Négative", "Neutral": "Neutre", "Positive": "Positive"}[x])
        parental_education = st.selectbox("Niveau d'éducation des parents", ["High School", "College", "Postgraduate"], index=1, format_func=lambda x: {"High School": "Lycée", "College": "Université", "Postgraduate": "3e cycle"}[x])
        distance_from_home = st.selectbox("Distance domicile-école", ["Near", "Moderate", "Far"], index=0, format_func=lambda x: {"Near": "Proche", "Moderate": "Moyenne", "Far": "Lointaine"}[x])
        extracurricular = st.selectbox("Activités extrascolaires", ["Yes", "No"], format_func=lambda x: "Oui" if x == "Yes" else "Non")
        learning_disabilities = st.selectbox("Troubles d'apprentissage", ["No", "Yes"], format_func=lambda x: "Non" if x == "No" else "Oui")

    values = {
        "Hours_Studied": hours_studied,
        "Attendance": attendance,
        "Sleep_Hours": sleep_hours,
        "Previous_Scores": previous_scores,
        "Tutoring_Sessions": tutoring_sessions,
        "Physical_Activity": physical_activity,
        "Gender": gender,
        "School_Type": school_type,
        "Internet_Access": internet_access,
        "Parental_Involvement": parental_involvement,
        "Access_to_Resources": access_to_resources,
        "Motivation_Level": motivation_level,
        "Family_Income": family_income,
        "Teacher_Quality": teacher_quality,
        "Peer_Influence": peer_influence,
        "Parental_Education_Level": parental_education,
        "Distance_from_Home": distance_from_home,
        "Extracurricular_Activities": extracurricular,
        "Learning_Disabilities": learning_disabilities,
    }

    if st.button("Prédire", type="primary"):
        X_new = build_encoded_row(values)
        pred = pack["ridge_all_variables_model"].predict(X_new)[0]
        st.success(f"Note prédite : {pred:.2f} / 100")

st.divider()
st.caption("Projet de prédiction de la note d'examen")
