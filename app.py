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


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model artifact: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_threshold() -> float:
    if not METRICS_PATH.exists():
        return 0.5
    data = json.loads(METRICS_PATH.read_text())
    selected = data.get("selected_model")
    for model in data.get("models", []):
        if model.get("name") == selected:
            return float(model.get("threshold", 0.5))
    return 0.5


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
    low_cut = max(0.20, threshold - 0.20)
    high_cut = min(0.80, threshold + 0.15)
    if prob < low_cut:
        return "Low"
    if prob < high_cut:
        return "Moderate"
    return "High"


def format_value(feature: str, value: float) -> str:
    label_map = VALUE_LABELS.get(feature, {})
    rounded = float(value)
    if rounded in label_map:
        return label_map[rounded]
    if float(rounded).is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}"


def explain_local_drivers(model, user_df: pd.DataFrame, reference: Dict[str, float], top_n: int = 5) -> pd.DataFrame:
    base_prob = float(model.predict_proba(user_df)[0, 1])
    rows = []
    for col in FEATURES:
        compare_df = user_df.copy()
        compare_df.loc[:, col] = reference[col]
        new_prob = float(model.predict_proba(compare_df)[0, 1])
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
        "trestbps": "Monitor and manage blood pressure through clinician-guided plan, sodium reduction, and regular activity.",
        "chol": "Prioritize lipid control with diet quality improvements and medical follow-up if needed.",
        "thalach": "Build aerobic capacity gradually with consistent moderate exercise.",
        "oldpeak": "Discuss exercise stress findings with a clinician; optimize exercise intensity and cardiovascular monitoring.",
        "exang": "Exercise-induced chest discomfort should be clinically evaluated before increasing training load.",
        "ca": "Coronary vessel findings are clinical risk markers; prioritize cardiology follow-up.",
        "fbs": "Tighten glucose control through diet, activity, and diabetes screening/management.",
        "cp": "Chest pain pattern is a high-signal clinical feature; use clinician evaluation for diagnosis.",
        "age": "Age is non-modifiable; focus action on modifiable factors like BP, lipids, activity, and glucose.",
        "thal": "Thalassemia-related signal is non-lifestyle; requires clinical interpretation.",
    }
    return mapping.get(feature, "Target this feature only with clinician-safe, personalized guidance.")


def main():
    st.set_page_config(page_title="Heart Risk Predictor", page_icon="❤️", layout="wide")
    st.title("Heart Disease Risk Predictor")
    st.caption("Model: trained on heart.csv schema with duplicate records removed")

    model = load_model()
    threshold = load_threshold()
    global_importance = load_global_importance()
    reference = load_reference_profiles()

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider(FEATURE_LABELS["age"], 18, 100, 54, help=FEATURE_HELP["age"])
        sex_label = st.selectbox(FEATURE_LABELS["sex"], ["Female", "Male"], index=1, help=FEATURE_HELP["sex"])
        cp_label = st.selectbox(
            FEATURE_LABELS["cp"],
            ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"],
            index=0,
            help=FEATURE_HELP["cp"],
        )
        trestbps = st.slider(FEATURE_LABELS["trestbps"], 80, 220, 130, help=FEATURE_HELP["trestbps"])
        chol = st.slider(FEATURE_LABELS["chol"], 100, 620, 240, help=FEATURE_HELP["chol"])

    with col2:
        fbs_label = st.selectbox(FEATURE_LABELS["fbs"], ["No", "Yes"], index=0, help=FEATURE_HELP["fbs"])
        restecg_label = st.selectbox(
            FEATURE_LABELS["restecg"],
            ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"],
            index=1,
            help=FEATURE_HELP["restecg"],
        )
        thalach = st.slider(FEATURE_LABELS["thalach"], 60, 220, 150, help=FEATURE_HELP["thalach"])
        exang_label = st.selectbox(FEATURE_LABELS["exang"], ["No", "Yes"], index=0, help=FEATURE_HELP["exang"])
        oldpeak = st.slider(FEATURE_LABELS["oldpeak"], 0.0, 7.0, 1.0, step=0.1, help=FEATURE_HELP["oldpeak"])

    with col3:
        slope_label = st.selectbox(
            FEATURE_LABELS["slope"],
            ["Upsloping", "Flat", "Downsloping"],
            index=2,
            help=FEATURE_HELP["slope"],
        )
        ca = st.selectbox(FEATURE_LABELS["ca"], [0, 1, 2, 3, 4], index=0, help=FEATURE_HELP["ca"])
        thal_label = st.selectbox(
            FEATURE_LABELS["thal"],
            ["Unknown", "Normal", "Fixed Defect", "Reversible Defect"],
            index=2,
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
        prob = float(model.predict_proba(user_df)[0, 1])
        pred = int(prob >= threshold)
        band = risk_band(prob, threshold)

        st.subheader("Prediction")
        st.metric("Predicted probability", f"{prob:.1%}")
        st.metric("Risk band", band)
        st.metric("Model classification", "Heart Disease Risk" if pred == 1 else "No Heart Disease Risk")
        st.caption(f"Decision threshold used from training: {threshold:.2f}")

        st.subheader("Top Risk Drivers (Local)")
        local = explain_local_drivers(model, user_df, reference, top_n=5)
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

        st.subheader("What Changed Could Reduce Risk")
        for _, row in local.iterrows():
            if row["risk_delta_if_changed"] <= 0:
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
