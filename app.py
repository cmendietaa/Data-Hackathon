#!/usr/bin/env python3
"""Streamlit UI for heart disease risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from heart_risk.preprocessing import load_and_prepare


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "metrics_summary.json"
IMPORTANCE_PATH = PROJECT_ROOT / "outputs" / "explainability" / "permutation_importance.csv"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "heart_disease.csv"

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar > 120 mg/dL",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "ST Slope",
    "ca": "Major Vessels (CA)",
    "thal": "Thalassemia",
}

VALUE_LABELS = {
    "sex": {0.0: "Female", 1.0: "Male"},
    "fbs": {0.0: "No", 1.0: "Yes"},
    "exang": {0.0: "No", 1.0: "Yes"},
    "cp": {
        0.0: "Typical Angina",
        1.0: "Atypical Angina",
        2.0: "Non-anginal Pain",
        3.0: "Asymptomatic",
    },
    "restecg": {
        0.0: "Normal",
        1.0: "ST-T Wave Abnormality",
        2.0: "Left Ventricular Hypertrophy",
    },
    "slope": {
        0.0: "Upsloping",
        1.0: "Flat",
        2.0: "Downsloping",
    },
    "thal": {
        0.0: "Unknown",
        1.0: "Normal",
        2.0: "Fixed Defect",
        3.0: "Reversible Defect",
    },
}

FEATURE_HELP = {
    "age": "Age in years",
    "sex": "Biological sex",
    "cp": "Chest pain category",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Whether fasting blood sugar is above 120 mg/dl",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise induced angina",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Number of major vessels colored by fluoroscopy (0-4)",
    "thal": "Thalassemia category",
}

MODIFIABLE_FEATURES = {"trestbps", "chol", "fbs", "thalach", "exang", "oldpeak"}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model artifact: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_model_context() -> Dict[str, float]:
    context = {"threshold": 0.5, "train_prevalence": 0.5, "n_rows": 0.0}
    if not METRICS_PATH.exists():
        return context
    data = json.loads(METRICS_PATH.read_text())
    context["train_prevalence"] = float(data.get("data_summary", {}).get("positive_rate", 0.5))
    context["n_rows"] = float(data.get("data_summary", {}).get("rows", 0))
    selected = data.get("selected_model")
    for model in data.get("models", []):
        if model.get("name") == selected:
            context["threshold"] = float(model.get("threshold", 0.5))
            return context
    return context


@st.cache_data
def load_global_importance() -> pd.DataFrame:
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH)
    return pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])


@st.cache_data
def load_reference_profiles() -> Dict[str, float]:
    if not DATA_PATH.exists():
        return {k: 0.0 for k in FEATURES}

    X, y, _ = load_and_prepare(DATA_PATH)
    ref = {}

    healthy = X.loc[y == 0]
    if healthy.empty:
        healthy = X

    for col in FEATURES:
        if col not in healthy.columns:
            ref[col] = 0.0
            continue
        if np.issubdtype(healthy[col].dtype, np.number):
            ref[col] = float(healthy[col].median())
        else:
            mode = healthy[col].mode(dropna=True)
            ref[col] = float(mode.iloc[0]) if not mode.empty else 0.0

    return ref


def to_input_df(values: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{k: values[k] for k in FEATURES}])


def risk_band(prob: float, threshold: float) -> str:
    _ = threshold
    if prob < 0.08:
        return "Low"
    if prob < 0.20:
        return "Moderate"
    return "High"


def adjust_probability_for_population(prob: float, train_prevalence: float, target_prevalence: float) -> float:
    """Adjust probability under prior-probability shift."""
    eps = 1e-6
    p = min(max(prob, eps), 1 - eps)
    pi_train = min(max(train_prevalence, eps), 1 - eps)
    pi_target = min(max(target_prevalence, eps), 1 - eps)

    odds = p / (1 - p)
    prior_ratio = (pi_target / (1 - pi_target)) / (pi_train / (1 - pi_train))
    adjusted_odds = odds * prior_ratio
    adjusted = adjusted_odds / (1 + adjusted_odds)
    return float(min(max(adjusted, 0.0), 1.0))


def confidence_note(adjusted_prob: float) -> str:
    if abs(adjusted_prob - 0.08) < 0.03 or abs(adjusted_prob - 0.20) < 0.03:
        return "Medium confidence: score is near a band boundary."
    return "Higher confidence: score is clearly inside one risk band."


def format_value(feature: str, value: float) -> str:
    label_map = VALUE_LABELS.get(feature, {})
    rounded = float(value)
    if rounded in label_map:
        return label_map[rounded]
    if float(rounded).is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}"


def explain_local_drivers(
    model,
    user_df: pd.DataFrame,
    reference: Dict[str, float],
    train_prevalence: float,
    population_prevalence: float,
    top_n: int = 5,
) -> pd.DataFrame:
    base_prob_raw = float(model.predict_proba(user_df)[0, 1])
    base_prob = adjust_probability_for_population(base_prob_raw, train_prevalence, population_prevalence)
    rows = []
    for col in FEATURES:
        compare_df = user_df.copy()
        compare_df.loc[:, col] = reference[col]
        new_prob_raw = float(model.predict_proba(compare_df)[0, 1])
        new_prob = adjust_probability_for_population(new_prob_raw, train_prevalence, population_prevalence)
        delta = base_prob - new_prob
        rows.append(
            {
                "feature": col,
                "current_value": float(user_df.iloc[0][col]),
                "healthy_reference": float(reference[col]),
                "risk_delta_if_changed": delta,
            }
        )

    out = pd.DataFrame(rows).sort_values("risk_delta_if_changed", ascending=False)
    return out.head(top_n)


def recommendation_for_feature(feature: str) -> str:
    mapping = {
        "trestbps": "Aim for healthier blood pressure with regular activity, lower sodium meals, and routine checkups.",
        "chol": "Improve cholesterol through food quality changes, exercise, and follow-up with your clinician.",
        "thalach": "Build heart fitness with steady aerobic exercise over time.",
        "oldpeak": "Talk with a clinician about exercise response and safe training intensity.",
        "exang": "If you have chest discomfort with exercise, get medical advice before increasing workout intensity.",
        "fbs": "Support healthy blood sugar with sleep, activity, and balanced nutrition.",
        "age": "Age cannot be changed; focus on daily habits you can control.",
    }
    return mapping.get(feature, "Focus on healthy daily habits and discuss personal risk with a clinician.")


def main():
    st.set_page_config(page_title="Heart Risk Predictor", page_icon="❤️", layout="wide")
    st.title("Heart Disease Risk Predictor")
    st.caption("A simple heart-health risk estimate based on your inputs")

    model = load_model()
    context = load_model_context()
    threshold = context["threshold"]
    train_prevalence = context["train_prevalence"]
    global_importance = load_global_importance()
    reference = load_reference_profiles()

    with st.expander("How this score is tuned for general users"):
        population_prevalence = st.slider(
            "Expected heart disease prevalence in your target population (%)",
            min_value=3,
            max_value=30,
            value=10,
            step=1,
            help="Lower values make the estimate closer to general-population screening risk instead of a high-risk cohort.",
        )
        population_prevalence = float(population_prevalence) / 100.0
        st.caption(
            f"Model training prevalence: {train_prevalence:.1%}. "
            f"Current population adjustment: {population_prevalence:.1%}."
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider(FEATURE_LABELS["age"], 18, 100, 40, help=FEATURE_HELP["age"])
        sex_label = st.selectbox(FEATURE_LABELS["sex"], ["Female", "Male"], index=0, help=FEATURE_HELP["sex"])
        cp_label = st.selectbox(
            FEATURE_LABELS["cp"],
            ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"],
            index=0,
            help=FEATURE_HELP["cp"],
        )
        trestbps = st.slider(FEATURE_LABELS["trestbps"], 80, 220, 115, help=FEATURE_HELP["trestbps"])
        chol = st.slider(FEATURE_LABELS["chol"], 100, 620, 180, help=FEATURE_HELP["chol"])

    with col2:
        fbs_label = st.selectbox(FEATURE_LABELS["fbs"], ["No", "Yes"], index=0, help=FEATURE_HELP["fbs"])
        restecg_label = st.selectbox(
            FEATURE_LABELS["restecg"],
            ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"],
            index=0,
            help=FEATURE_HELP["restecg"],
        )
        thalach = st.slider(FEATURE_LABELS["thalach"], 60, 220, 170, help=FEATURE_HELP["thalach"])
        exang_label = st.selectbox(FEATURE_LABELS["exang"], ["No", "Yes"], index=0, help=FEATURE_HELP["exang"])
        oldpeak = st.slider(FEATURE_LABELS["oldpeak"], 0.0, 7.0, 0.0, step=0.1, help=FEATURE_HELP["oldpeak"])

    with col3:
        slope_label = st.selectbox(
            FEATURE_LABELS["slope"],
            ["Upsloping", "Flat", "Downsloping"],
            index=0,
            help=FEATURE_HELP["slope"],
        )
        ca = st.selectbox(FEATURE_LABELS["ca"], [0, 1, 2, 3, 4], index=0, help=FEATURE_HELP["ca"])
        thal_label = st.selectbox(
            FEATURE_LABELS["thal"],
            ["Unknown", "Normal", "Fixed Defect", "Reversible Defect"],
            index=1,
            help=FEATURE_HELP["thal"],
        )

    sex = {"Female": 0.0, "Male": 1.0}[sex_label]
    cp = {
        "Typical Angina": 0.0,
        "Atypical Angina": 1.0,
        "Non-anginal Pain": 2.0,
        "Asymptomatic": 3.0,
    }[cp_label]
    fbs = {"No": 0.0, "Yes": 1.0}[fbs_label]
    restecg = {"Normal": 0.0, "ST-T Wave Abnormality": 1.0, "Left Ventricular Hypertrophy": 2.0}[restecg_label]
    exang = {"No": 0.0, "Yes": 1.0}[exang_label]
    slope = {"Upsloping": 0.0, "Flat": 1.0, "Downsloping": 2.0}[slope_label]
    thal = {"Unknown": 0.0, "Normal": 1.0, "Fixed Defect": 2.0, "Reversible Defect": 3.0}[thal_label]

    user_values = {
        "age": float(age),
        "sex": float(sex),
        "cp": float(cp),
        "trestbps": float(trestbps),
        "chol": float(chol),
        "fbs": float(fbs),
        "restecg": float(restecg),
        "thalach": float(thalach),
        "exang": float(exang),
        "oldpeak": float(oldpeak),
        "slope": float(slope),
        "ca": float(ca),
        "thal": float(thal),
    }

    if st.button("Predict Risk", type="primary"):
        user_df = to_input_df(user_values)
        raw_prob = float(model.predict_proba(user_df)[0, 1])
        adjusted_prob = adjust_probability_for_population(raw_prob, train_prevalence, population_prevalence)
        adjusted_threshold = adjust_probability_for_population(threshold, train_prevalence, population_prevalence)
        pred = int(adjusted_prob >= adjusted_threshold)
        band = risk_band(adjusted_prob, adjusted_threshold)

        st.subheader("Your Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Population-adjusted risk", f"{adjusted_prob:.1%}")
        m2.metric("Cohort model score", f"{raw_prob:.1%}")
        m3.metric("Risk band", band)
        st.metric("Model flag", "Higher Risk" if pred == 1 else "Lower Risk")
        st.caption(
            f"Adjusted decision threshold: {adjusted_threshold:.2f} "
            f"(original cohort threshold: {threshold:.2f})."
        )
        st.info(confidence_note(adjusted_prob))
        st.caption(
            "This score is a screening aid, not a diagnosis. If symptoms are present, seek medical care."
        )

        st.subheader("Top Drivers For Your Score")
        local = explain_local_drivers(
            model,
            user_df,
            reference,
            train_prevalence=train_prevalence,
            population_prevalence=population_prevalence,
            top_n=6,
        )
        st.metric("Risk band", band)
        st.metric("Model classification", "Heart Disease Risk" if pred == 1 else "No Heart Disease Risk")
        st.caption(f"Decision threshold used from training: {threshold:.2f}")

        local_display = local.copy()
        local_display["feature"] = local_display["feature"].map(lambda x: FEATURE_LABELS.get(x, x))
        local_display["current_value"] = local.apply(
            lambda r: format_value(r["feature"], float(r["current_value"])), axis=1
        )
        local_display["healthy_reference"] = local.apply(
            lambda r: format_value(r["feature"], float(r["healthy_reference"])), axis=1
        )
        local_display = local_display.rename(
            columns={
                "feature": "Feature",
                "current_value": "Current Value",
                "healthy_reference": "Healthy Reference",
                "risk_delta_if_changed": "Estimated Risk Reduction",
            }
        )
        st.dataframe(local_display, use_container_width=True)

        st.subheader("What You Can Change")
        modifiable_rows = local[(local["risk_delta_if_changed"] > 0) & (local["feature"].isin(MODIFIABLE_FEATURES))]
        if modifiable_rows.empty:
            st.markdown("- Keep regular checkups, stay active, and focus on sleep, nutrition, and stress management.")
        for _, row in local.iterrows():
            if row["risk_delta_if_changed"] <= 0 or row["feature"] not in MODIFIABLE_FEATURES:
                continue
            feature = row["feature"]
            st.markdown(
                f"- **{FEATURE_LABELS.get(feature, feature)}**: Changing from `{format_value(feature, row['current_value'])}` toward "
                f"`{format_value(feature, row['healthy_reference'])}` could reduce risk by about "
                f"`{row['risk_delta_if_changed']:.1%}` in model estimate. {recommendation_for_feature(feature)}"
            )

        st.subheader("Global Feature Importance")
        if not global_importance.empty:
            display_importance = global_importance.head(10).copy()
            display_importance["feature"] = display_importance["feature"].map(lambda x: FEATURE_LABELS.get(x, x))
            display_importance = display_importance.rename(
                columns={
                    "feature": "Feature",
                    "importance_mean": "Importance (Mean)",
                    "importance_std": "Importance (Std)",
                }
            )
            st.dataframe(display_importance, use_container_width=True)
        else:
            st.info("Global importance file not found yet. Run training first.")

        st.warning("This tool is for educational/datathon use only. It is not medical advice.")


if __name__ == "__main__":
    main()
