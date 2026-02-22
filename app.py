#!/usr/bin/env python3
"""Streamlit UI for heart disease risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from heart_risk.preprocessing import load_and_prepare

# Visual theme: warm, clean, accessible
PALETTE = {
    "bg_soft": "#faf8f5",
    "card_bg": "#ffffff",
    "accent": "#c94b62",
    "accent_soft": "#e8a0a8",
    "slate": "#3d5a80",
    "teal": "#4ecdc4",
    "no_disease": "#5b9bd5",
    "disease": "#e07a5f",
    "your_value": "#2d3142",
    "text_muted": "#6b7280",
}
sns.set_theme(style="whitegrid", palette="husl", font="sans-serif")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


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
    "age": "Age (years)",
    "sex": "Sex",
    "cp": "Type of chest pain (if any)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar high? (>120 mg/dL)",
    "restecg": "Resting ECG result",
    "thalach": "Max heart rate (e.g. from exercise or stress test)",
    "exang": "Chest pain during exercise?",
    "oldpeak": "ST depression (from stress test)",
    "slope": "ST slope (from stress test)",
    "ca": "Number of major vessels (from angiogram)",
    "thal": "Thalassemia / blood flow (from test)",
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
    "age": "Your age in years.",
    "sex": "Biological sex (for the model's reference).",
    "cp": "Chest pain type: Typical angina (tightness with effort), Atypical angina, Non-anginal pain, or Asymptomatic (no chest pain). Your doctor can help you choose if unsure.",
    "trestbps": "Resting blood pressure in mm Hg. Use a recent reading from a home monitor or a check-up.",
    "chol": "Total cholesterol in mg/dL from a recent blood test.",
    "fbs": "Whether your fasting blood sugar was above 120 mg/dL on a recent blood test (often used as a diabetes screening cutoff).",
    "restecg": "Result of a resting ECG (electrocardiogram)—the heart tracing test done at the doctor's office. Normal = no major changes; ST-T abnormality = small wave changes; LVH = left ventricular hypertrophy (thickened heart wall). Your doctor or the test report will say which.",
    "thalach": "Maximum heart rate you reached, e.g. during a treadmill or exercise stress test, or during vigorous exercise. In bpm.",
    "exang": "Did you get chest pain or tightness when you exercised or did a stress test? Yes or No.",
    "oldpeak": "ST depression value from an exercise stress test (how much the ECG segment dipped). Only your stress test report has this; ask your doctor if you don't have it—otherwise use 0 if unknown.",
    "slope": "Slope of the ST segment from an exercise stress test (Upsloping / Flat / Downsloping). On the stress test report; use Upsloping if unknown.",
    "ca": "Number of major heart vessels (0–4) with narrowing, from a cardiac catheterization (angiogram). You cannot know this yourself—only a doctor gets this from that test. Use 0 if you have never had an angiogram.",
    "thal": "Thalassemia or blood flow defect category from a blood or cardiac test (Normal, Fixed defect, Reversible defect). Use Normal if you don't know or haven't been tested.",
}

MODIFIABLE_FEATURES = {"trestbps", "chol", "fbs", "thalach", "exang", "oldpeak"}

# Numeric features to show "where you stand" distribution plots (dataset vs your value).
NUMERIC_VIZ_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]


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
def load_dataset_for_viz() -> Optional[pd.DataFrame]:
    """Load training data with target for visualizations. Returns None if data missing."""
    if not DATA_PATH.exists():
        return None
    try:
        X, y, _ = load_and_prepare(DATA_PATH)
        df = X[FEATURES].copy() if all(c in X.columns for c in FEATURES) else None
        if df is None:
            return None
        df["Heart_Disease"] = y.values
        return df
    except Exception:
        return None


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


def plot_global_importance(importance_df: pd.DataFrame) -> plt.Figure:
    """Bar chart of feature importance (from permutation importance)."""
    if importance_df.empty or "importance_mean" not in importance_df.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No importance data. Run training first.", ha="center", va="center")
        return fig
    plot_df = importance_df.head(12).copy()
    plot_df["feature"] = plot_df["feature"].map(lambda x: FEATURE_LABELS.get(x, x))
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["card_bg"])
    ax.set_facecolor(PALETTE["card_bg"])
    y_pos = range(len(plot_df))
    bars = ax.barh(
        y_pos,
        plot_df["importance_mean"],
        xerr=plot_df.get("importance_std", 0),
        capsize=4,
        color=PALETTE["slate"],
        alpha=0.85,
        height=0.7,
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"], fontsize=10)
    ax.set_xlabel("Importance (mean decrease in score)", fontsize=10)
    ax.set_title("What drives heart disease risk in the model?", fontsize=12, fontweight=600)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    fig.tight_layout()
    return fig


def plot_feature_distribution_by_outcome(
    df: pd.DataFrame, feature: str, user_value: float, title: str
) -> plt.Figure:
    """KDE of feature by Heart_Disease with vertical line at user value."""
    fig, ax = plt.subplots(figsize=(6.5, 4), facecolor=PALETTE["card_bg"])
    ax.set_facecolor(PALETTE["card_bg"])
    colors = [PALETTE["no_disease"], PALETTE["disease"]]
    for i, (outcome, label) in enumerate([(0, "No heart disease"), (1, "Heart disease")]):
        subset = df.loc[df["Heart_Disease"] == outcome, feature].dropna()
        if subset.empty:
            continue
        sns.kdeplot(subset, ax=ax, label=label, fill=True, alpha=0.45, color=colors[i])
    ax.axvline(
        user_value,
        color=PALETTE["your_value"],
        linestyle="--",
        linewidth=2.5,
        label="Your value",
        zorder=5,
    )
    ax.set_xlabel(title, fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(f"Where your value sits: {title}", fontsize=11, fontweight=600)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    return fig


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


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        /* Ensure all main content text is dark and readable on light background */
        .main, .main p, .main span, .main label, .main a, [data-testid="stAppViewContainer"],
        [data-testid="stMarkdown"], [data-testid="stCaptionContainer"] { color: #1f2937 !important; }
        .main .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px; }
        div[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; color: #1f2937 !important; }
        div[data-testid="stMetricLabel"] { color: #4b5563 !important; font-size: 0.9rem; }
        .stExpander { border-radius: 10px; border: 1px solid #eee; background: #ffffff; }
        .stExpander label, .stExpander p { color: #1f2937 !important; }
        .stButton > button { border-radius: 8px; font-weight: 600; padding: 0.5rem 1.5rem; color: #1f2937; }
        .stButton > button[kind="primary"] { background: linear-gradient(135deg, #c94b62 0%, #b83a50 100%); border: none; color: white !important; }
        .stButton > button[kind="primary"]:hover { background: linear-gradient(135deg, #b83a50 0%, #a02d42 100%); color: white !important; }
        h1 { color: #1f2937 !important; font-weight: 700; letter-spacing: -0.02em; }
        h2, h3 { color: #1f2937 !important; font-weight: 600; margin-top: 1.5rem; }
        /* Hero: solid fallback so text is always readable */
        .hero { background: #3d5a80; background: linear-gradient(135deg, #3d5a80 0%, #5b9bd5 100%); color: #ffffff !important; padding: 1.5rem 1.25rem; border-radius: 12px; margin-bottom: 1.5rem; }
        .hero h1, .hero p { color: #ffffff !important; margin: 0.35rem 0 0 0; opacity: 1; font-size: 0.95rem; }
        .hero h1 { margin: 0; font-size: 1.75rem; }
        section[data-testid="stSidebar"] { background: #f8f6f3; }
        section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p { color: #1f2937 !important; }
        hr { border: none; height: 1px; background: linear-gradient(90deg, transparent, #e5e7eb, transparent); margin: 1.5rem 0; }
        /* Selectbox trigger: white text on dark */
        [data-testid="stSelectbox"] label, [data-testid="stSelectbox"] div, [data-testid="stSelectbox"] span,
        [data-testid="stSelectbox"] p { color: #ffffff !important; }
        [data-testid="stSelectbox"] > div > div { background-color: #2d3142 !important; color: #ffffff !important; border: 1px solid #4b5563; }
        /* Dropdown menu when open: force white text on dark for DEFAULT (no hover) - every possible element */
        [role="listbox"],
        [role="listbox"] *,
        [role="option"],
        [role="option"] *,
        [role="option"] span, [role="option"] div, [role="option"] p, [role="option"] li,
        [data-baseweb="menu"], [data-baseweb="menu"] *, [data-baseweb="menu"] span, [data-baseweb="menu"] div,
        [data-baseweb="list"] *, [data-baseweb="list"] li, [data-baseweb="list"] span, [data-baseweb="list"] div,
        li[role="option"], li[role="option"] *, [data-radix-collection-item], [data-radix-collection-item] *,
        [data-baseweb="popover"] *, [data-baseweb="popover"] div, [data-baseweb="popover"] span {
            color: #ffffff !important;
            background-color: #2d3142 !important;
        }
        /* Hover: slightly lighter so it stands out, text stays white */
        [role="option"]:hover, [role="option"]:hover *,
        [data-highlighted], [data-highlighted] * { color: #ffffff !important; background-color: #3d5a80 !important; }
        select, select option { color: #ffffff !important; background-color: #2d3142 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Heart Risk Predictor", page_icon="❤️", layout="wide", initial_sidebar_state="auto")
    inject_custom_css()

    st.markdown(
        '<div class="hero">'
        '<h1>❤️ Heart Disease Risk Predictor</h1>'
        '<p>A simple heart-health estimate based on your inputs. For education only — not medical advice.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ What do I need to fill in? Where do these values come from?", expanded=True):
        st.markdown(
            "**You can often get these from yourself or a recent check-up:**\n"
            "- **Age, sex** — you know these.\n"
            "- **Chest pain type** — describe any chest discomfort (or choose “Asymptomatic” if none). A doctor can help you label it.\n"
            "- **Resting blood pressure** — from a home monitor or a recent doctor’s visit.\n"
            "- **Cholesterol** — from a recent blood test (lipid panel).\n"
            "- **Fasting blood sugar** — from a recent blood test (e.g. “above 120” = Yes).\n"
            "- **Max heart rate** — from a treadmill/exercise stress test, or the highest pulse you’ve seen during hard exercise (in bpm).\n"
            "- **Chest pain during exercise?** — Yes/No based on your experience."
        )
        st.markdown(
            "**These usually come from a doctor or a test report:**\n"
            "- **Resting ECG result** — from a routine **electrocardiogram** (the sticker/wire heart tracing at the doctor’s). The report will say Normal, ST-T abnormality, or Left ventricular hypertrophy.\n"
            "- **Number of major vessels** — from a **cardiac catheterization (angiogram)** only. You can’t know this yourself; use **0** if you’ve never had that test.\n"
            "- **Thalassemia / blood flow** — from a blood or cardiac test. Choose **Normal** if you don’t know.\n"
            "- **ST depression & ST slope** — from an **exercise stress test** report. If you don’t have the report, use **ST depression = 0** and **Slope = Upsloping** as a default."
        )
        st.caption("Hover over each field below for a short explanation. This tool is for education only, not medical advice.")

    with st.expander("Explore the dataset (what the model was trained on)"):
        viz_df = load_dataset_for_viz()
        if viz_df is not None:
            n_total = len(viz_df)
            n_positive = int(viz_df["Heart_Disease"].sum())
            st.markdown(
                f"The model was trained on **{n_total}** people: "
                f"**{n_positive}** with heart disease and **{n_total - n_positive}** without."
            )
            fig_balance, ax = plt.subplots(figsize=(5, 3.5), facecolor=PALETTE["card_bg"])
            ax.set_facecolor(PALETTE["card_bg"])
            viz_df["Heart_Disease"].value_counts().sort_index().plot(
                kind="bar", ax=ax, color=[PALETTE["no_disease"], PALETTE["disease"]], alpha=0.9, edgecolor="white", linewidth=1.2
            )
            ax.set_xticklabels(["No heart disease", "Heart disease"], rotation=0, fontsize=10)
            ax.set_ylabel("Count", fontsize=10)
            ax.set_title("Class balance in training data", fontsize=11, fontweight=600)
            ax.grid(axis="y", alpha=0.3, linestyle="--")
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            fig_balance.tight_layout()
            st.pyplot(fig_balance)
            plt.close(fig_balance)
            global_imp = load_global_importance()
            if not global_imp.empty:
                st.markdown("**What drives risk in the model?** (global feature importance)")
                fig_imp = plot_global_importance(global_imp)
                st.pyplot(fig_imp)
                plt.close(fig_imp)
        else:
            st.caption("No dataset loaded. Add data/raw/heart_disease.csv to see summaries.")

    st.markdown("---")
    st.subheader("📋 Your health inputs")
    st.caption("Enter your values below (or use defaults). Hover over labels for help.")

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

    st.markdown("")
    if st.button("Predict Risk", type="primary", use_container_width=False):
        user_df = to_input_df(user_values)
        raw_prob = float(model.predict_proba(user_df)[0, 1])
        adjusted_prob = adjust_probability_for_population(raw_prob, train_prevalence, population_prevalence)
        adjusted_threshold = adjust_probability_for_population(threshold, train_prevalence, population_prevalence)
        pred = int(adjusted_prob >= adjusted_threshold)
        band = risk_band(adjusted_prob, adjusted_threshold)

        st.markdown("---")
        st.subheader("📊 Your result")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Population-adjusted risk", f"{adjusted_prob:.1%}")
        m2.metric("Cohort model score", f"{raw_prob:.1%}")
        m3.metric("Risk band", band)
        m4.metric("Model flag", "Higher risk" if pred == 1 else "Lower risk")
        st.caption(
            f"Adjusted decision threshold: {adjusted_threshold:.2f} "
            f"(original cohort threshold: {threshold:.2f})."
        )
        st.info(confidence_note(adjusted_prob))
        st.caption(
            "This score is a screening aid, not a diagnosis. If symptoms are present, seek medical care."
        )

        st.markdown("---")
        st.subheader("🎯 Top drivers for your score")
        local = explain_local_drivers(
            model,
            user_df,
            reference,
            train_prevalence=train_prevalence,
            population_prevalence=population_prevalence,
            top_n=6,
        )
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

        st.subheader("💡 What you can change")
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

        st.subheader("📈 Global feature importance")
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

        st.markdown("---")
        st.subheader("📉 How the dataset explains heart disease risk")
        st.caption(
            "Charts show what the model learned from the data and where your values sit "
            "compared to people with vs without heart disease in the training set."
        )
        viz_df = load_dataset_for_viz()
        if viz_df is not None and not global_importance.empty:
            fig_imp = plot_global_importance(global_importance)
            st.pyplot(fig_imp)
            plt.close(fig_imp)
        if viz_df is not None:
            st.markdown("**Where your values sit in the training data** (dashed line = your input)")
            for feat in NUMERIC_VIZ_FEATURES:
                if feat not in viz_df.columns or feat not in user_values:
                    continue
                title = FEATURE_LABELS.get(feat, feat)
                fig_dist = plot_feature_distribution_by_outcome(
                    viz_df, feat, float(user_values[feat]), title
                )
                st.pyplot(fig_dist)
                plt.close(fig_dist)
        else:
            st.info("Dataset not loaded. Add data/raw/heart_disease.csv and re-run to see distribution charts.")

        st.markdown("---")
        st.markdown(
            '<p style="color: #6b7280; font-size: 0.85rem;">'
            '⚠️ This tool is for educational and datathon use only. It is not medical advice.'
            '</p>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
